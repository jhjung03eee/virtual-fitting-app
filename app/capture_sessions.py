"""QR 촬영의 PC/휴대폰 연결을 관리하는 단일 프로세스용 임시 저장소.

Gradio, GPU, 파일 저장 없이 동작한다. 웹 연결 시 owner_id/mobile_id에는
서버 측 세션에 보관한 무작위 식별자를 사용한다. URL이나 폼에서 받은 값을
소유자 식별자로 사용하지 않는다. QR에는 create()가 반환한 token만 넣는다.

웹은 create -> connect -> begin_submission -> submit_photo -> peek_result -> acknowledge 순서로 사용한다.
take_photo/take_result는 한 번에 소비하는 기존 호출을 위해 유지한다.
submit_photo에는 후속 사진 검사 단계에서 확인한 이미지 bytes를 전달한다.
검사 중에는 lock을 잡지 않으며, 검사가 끝난 뒤에도 만료/취소를 다시 확인한다.

PC 표시 확인/취소 시 저장소의 사진 참조를 제거한다. 만료 자료는 저장소 호출 시
정리하며, 유휴 시간에도 지우려면 서버에서 cleanup_expired()를 주기 호출한다.
프로세스가 재시작되면 모든 연결은 종료된다. 여러 worker 간 공유는 지원하지 않는다.
"""
from dataclasses import dataclass, field
from copy import deepcopy
import math
import secrets
import threading
import time
from typing import Callable, Optional


class CaptureSessionError(ValueError):
    """화면에서 구분할 수 있는 오류 코드. 연결 코드나 사진은 메시지에 넣지 않는다."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class CaptureTicket:
    token: str = field(repr=False)
    expires_in: float


@dataclass(frozen=True)
class CaptureStatus:
    state: str                 # waiting / connected / checking / ready / delivered
    expires_in: float          # 남은 초. 확인하거나 전송해도 만료 시각은 연장하지 않는다.
    delivery_id: str = field(default='', repr=False)
    request_id: Optional[str] = field(default=None, repr=False)


@dataclass(frozen=True)
class CapturedPhoto:
    photo: bytes = field(repr=False)
    review: Optional[dict] = field(default=None, repr=False)
    guide: Optional[bytes] = field(default=None, repr=False)
    delivery_id: str = field(default='', repr=False)


@dataclass(repr=False)
class _Session:
    owner_id: str
    deadline: float
    mobile_id: Optional[str] = None
    photo: Optional[bytes] = None
    review: Optional[dict] = None
    guide: Optional[bytes] = None
    checking_id: Optional[str] = None
    delivery_id: str = ''
    request_id: Optional[str] = None
    delivered: bool = False


class CaptureSessions:
    """PC마다 활성 연결 하나, 연결마다 휴대폰 하나와 현재 사진 한 장을 허용한다.

    한 서버 프로세스에서 인스턴스 하나를 여러 Gradio 세션이 공유한다.
    잠금으로 재발급/취소/전송/수신을 직렬화해 오래된 요청이 새 연결을
    덮어쓰거나 사진 한 장이 두 번 전달되는 것을 막는다.
    """

    def __init__(self, ttl_seconds: float = 600, max_sessions: int = 32,
                 max_photo_bytes: int = 10 * 1024 * 1024,
                 clock: Callable[[], float] = time.monotonic):
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError('ttl_seconds는 유한한 양수여야 합니다.')
        for name, value in (('max_sessions', max_sessions), ('max_photo_bytes', max_photo_bytes)):
            if type(value) is not int or value <= 0:
                raise ValueError(f'{name}는 양의 정수여야 합니다.')
        self._ttl = ttl_seconds
        self._max_sessions = max_sessions
        self._max_photo_bytes = max_photo_bytes
        self._clock = clock
        self._sessions = {}
        self._owners = {}
        self._lock = threading.Lock()

    def create(self, owner_id: str) -> CaptureTicket:
        """10분짜리 QR용 무작위 코드를 발급한다. 같은 PC의 이전 연결은 폐기한다."""
        self._validate_id(owner_id)
        with self._lock:
            now = self._clock()
            self._cleanup_locked(now)
            previous = self._owners.get(owner_id)
            if previous is None and len(self._sessions) >= self._max_sessions:
                raise CaptureSessionError('capacity', '촬영 연결이 많아요. 잠시 후 다시 시도해 주세요.')
            token = secrets.token_urlsafe(32)
            while token in self._sessions:
                token = secrets.token_urlsafe(32)
            if previous is not None:
                self._remove_locked(previous)
            self._sessions[token] = _Session(owner_id, now + self._ttl)
            self._owners[owner_id] = token
            return CaptureTicket(token, self._ttl)

    def connect(self, token: str, mobile_id: str) -> CaptureStatus:
        """첫 휴대폰을 연결한다. 같은 휴대폰의 재요청은 허용하지만 다른 폰은 거절한다."""
        self._validate_id(mobile_id)
        with self._lock:
            session, now = self._get_locked(token)
            if session.mobile_id is not None and session.mobile_id != mobile_id:
                raise CaptureSessionError('already_connected', '이미 다른 휴대폰이 연결되어 있어요.')
            session.mobile_id = mobile_id
            return self._status(session, now)

    def mobile_status(self, token: str, mobile_id: str) -> CaptureStatus:
        """사진 검사 전에 이미 연결된 휴대폰인지 확인한다. 새 연결을 만들지는 않는다."""
        self._validate_id(mobile_id)
        with self._lock:
            session, now = self._get_locked(token)
            if session.mobile_id != mobile_id:
                raise CaptureSessionError('not_connected', '연결된 휴대폰에서 다시 시도해 주세요.')
            return self._status(session, now)

    def submit_photo(self, token: str, mobile_id: str, photo: bytes,
                     review: Optional[dict] = None, guide: Optional[bytes] = None,
                     *, request_id=None, replaces=None) -> CaptureStatus:
        """검사한 사진을 보관한다. 명시적으로 재촬영한 새 요청만 현재 사진을 교체한다.

        이미지 디코딩/방향 보정/자세 검사는 호출하는 쪽에서 수행한다.
        이 계층은 연결 소유권, 유효시간, 중복 전송, 저장할 바이트 수를 검사한다.
        """
        self._validate_id(mobile_id)
        if not isinstance(photo, bytes) or not photo:
            raise CaptureSessionError('invalid_photo', '전송할 사진 데이터가 없거나 형식이 잘못됐어요.')
        if len(photo) > self._max_photo_bytes:
            raise CaptureSessionError('photo_too_large', '사진 용량이 너무 커요. 크기를 줄여 다시 보내 주세요.')
        if guide is not None and (not isinstance(guide, bytes) or len(guide) > self._max_photo_bytes):
            raise CaptureSessionError('invalid_photo', '검사 결과 이미지 형식이나 크기가 잘못됐어요.')
        if review is not None and not isinstance(review, dict):
            raise ValueError('review는 dict여야 합니다.')
        with self._lock:
            session, now = self._get_locked(token)
            if session.mobile_id != mobile_id:
                raise CaptureSessionError('not_connected', '이 휴대폰과 연결되지 않았어요. QR을 다시 확인해 주세요.')
            if request_id is not None and session.checking_id != request_id:
                raise CaptureSessionError('stale_delivery', '이전 사진의 요청이에요. 현재 사진으로 다시 시도해 주세요.')
            if session.photo is not None or session.delivered:
                if (request_id is None or not isinstance(replaces, str) or not replaces
                        or not secrets.compare_digest(session.delivery_id, replaces)):
                    raise CaptureSessionError('already_submitted', '이미 사진을 전송했어요. PC에서 확인해 주세요.')
            session.photo = photo
            session.review = deepcopy(review)
            session.guide = guide
            session.delivery_id = secrets.token_urlsafe(24)
            session.request_id = request_id or session.checking_id
            session.checking_id = None
            session.delivered = False
            return self._status(session, now)

    def begin_submission(self, token, mobile_id, request_id, replaces=None):
        """동일 연결의 재전송이 사진 검사를 동시에 실행하지 못하게 한다."""
        self._validate_id(mobile_id)
        self._validate_id(request_id)
        with self._lock:
            session, now = self._get_locked(token)
            if session.mobile_id != mobile_id:
                raise CaptureSessionError('not_connected', '연결된 휴대폰에서 다시 시도해 주세요.')
            status = self._status(session, now)
            if session.checking_id or session.request_id == request_id:
                return False, status
            if replaces is not None:
                if (not isinstance(replaces, str) or not replaces or not session.delivery_id
                        or not secrets.compare_digest(session.delivery_id, replaces)):
                    raise CaptureSessionError('stale_delivery', '이전 사진의 요청이에요. 현재 사진으로 다시 시도해 주세요.')
            elif status.state in ('ready', 'delivered'):
                return False, status
            session.checking_id = request_id
            return True, self._status(session, now)

    def end_submission(self, token, mobile_id, request_id):
        with self._lock:
            session = self._sessions.get(token)
            if session is not None and session.mobile_id == mobile_id and session.checking_id == request_id:
                session.checking_id = None

    def mobile_report(self, token, mobile_id):
        """응답이 유실돼도 같은 휴대폰만 서버 접수/PC 표시 완료 상태를 확인한다."""
        self._validate_id(mobile_id)
        with self._lock:
            session, now = self._get_locked(token)
            if session.mobile_id != mobile_id:
                raise CaptureSessionError('not_connected', '연결된 휴대폰에서 다시 시도해 주세요.')
            return self._status(session, now), deepcopy(session.review), session.guide

    def peek_result(self, token, owner_id):
        """PC 표시 확인 전까지 결과를 유지해 수신 응답 유실 후 재전달할 수 있게 한다."""
        self._validate_id(owner_id)
        with self._lock:
            session, _ = self._get_locked(token, owner_id)
            if session.photo is None:
                return None
            return CapturedPhoto(session.photo, deepcopy(session.review), session.guide, session.delivery_id)

    def acknowledge(self, token, owner_id, delivery_id):
        """정확한 전달 ID의 PC 표시를 확인한다. 중복 확인은 같은 결과를 반환한다."""
        self._validate_id(owner_id)
        with self._lock:
            session, _ = self._get_locked(token, owner_id)
            if not isinstance(delivery_id, str) or not delivery_id or not secrets.compare_digest(session.delivery_id, delivery_id):
                raise CaptureSessionError('stale_delivery', '이전 사진의 수신 확인이에요. 현재 연결을 다시 확인해 주세요.')
            session.delivered = True
            session.photo = session.guide = None
            # 작은 판정/접수 상태만 원래 QR 만료까지 유지한다. 사진 bytes는 남기지 않는다.
            return True

    def status(self, token: str, owner_id: str) -> CaptureStatus:
        """발급한 PC만 상태를 확인한다. 사진이나 휴대폰 식별자는 반환하지 않는다."""
        self._validate_id(owner_id)
        with self._lock:
            session, now = self._get_locked(token, owner_id)
            return self._status(session, now)

    def owner_token(self, owner_id):
        self._validate_id(owner_id)
        with self._lock:
            self._cleanup_locked(self._clock())
            token = self._owners.get(owner_id)
            return token

    def take_photo(self, token: str, owner_id: str) -> Optional[bytes]:
        """사진을 해당 PC에 한 번 전달하고 연결을 종료한다. 아직 전송 전이면 None."""
        result = self.take_result(token, owner_id)
        return result.photo if result is not None else None

    def take_result(self, token: str, owner_id: str) -> Optional[CapturedPhoto]:
        """4단계 PC 등록용. 사진과 캐시한 검사 결과를 함께 한 번만 반환한다."""
        self._validate_id(owner_id)
        with self._lock:
            session, _ = self._get_locked(token, owner_id)
            if session.photo is None:
                return None
            result = CapturedPhoto(session.photo, session.review, session.guide)
            self._remove_locked(token)
            return result

    def cancel(self, token: str, owner_id: str) -> bool:
        """PC의 재촬영 취소/직접 업로드 시 사용. 이전 token으로 새 연결을 취소할 수 없다."""
        self._validate_id(owner_id)
        with self._lock:
            self._cleanup_locked(self._clock())
            self._validate_token(token)
            session = self._sessions.get(token)
            if session is None:
                return False
            if session.owner_id != owner_id:
                self._invalid_session()
            self._remove_locked(token)
            return True

    def cleanup_expired(self) -> int:
        """만료된 연결과 사진 참조를 제거하고 정리한 연결 수를 반환한다."""
        with self._lock:
            return self._cleanup_locked(self._clock())

    @staticmethod
    def _validate_id(value):
        if not isinstance(value, str) or not value.strip():
            raise CaptureSessionError('invalid_client', '화면 연결을 확인할 수 없어요. 다시 접속해 주세요.')

    @staticmethod
    def _validate_token(token):
        if not isinstance(token, str) or not token:
            CaptureSessions._invalid_session()

    @staticmethod
    def _invalid_session():
        # 없는 코드와 타 PC 소유 코드를 동일하게 취급해 연결 정보를 노출하지 않는다.
        raise CaptureSessionError('invalid_session', '연결이 만료되었거나 종료됐어요. PC에서 QR을 다시 만들어 주세요.')

    def _get_locked(self, token, owner_id=None):
        now = self._clock()
        self._cleanup_locked(now)
        self._validate_token(token)
        session = self._sessions.get(token)
        if session is None or (owner_id is not None and session.owner_id != owner_id):
            self._invalid_session()
        return session, now

    @staticmethod
    def _status(session, now):
        state = ('checking' if session.checking_id else 'delivered' if session.delivered
                 else 'ready' if session.photo is not None else 'connected' if session.mobile_id else 'waiting')
        return CaptureStatus(state, max(0.0, session.deadline - now), session.delivery_id, session.request_id)

    def _remove_locked(self, token):
        session = self._sessions.pop(token)
        session.photo = None
        session.review = None
        session.guide = None
        if self._owners.get(session.owner_id) == token:
            del self._owners[session.owner_id]

    def _cleanup_locked(self, now):
        expired = [token for token, session in self._sessions.items() if session.deadline <= now]
        for token in expired:
            self._remove_locked(token)
        return len(expired)
