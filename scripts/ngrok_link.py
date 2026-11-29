"""화면 미리보기의 HTTPS 공유 연결. 인증 정보는 사용자 ngrok 설정에만 저장한다."""
import getpass
import logging
import os
from pathlib import Path
import re
import sys
import subprocess
from urllib.parse import urlsplit


class NgrokSetupError(RuntimeError):
    pass


def parse_auth_token(value):
    """토큰 또는 대시보드의 등록 명령에서 값만 추출한다. 복사한 명령은 실행하지 않는다."""
    value = value.strip()
    command = re.fullmatch(r'ngrok(?:\.exe)?\s+config\s+add-authtoken\s+(.+)', value,
                           flags=re.IGNORECASE)
    if command:
        value = command.group(1).strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
        value = value[1:-1].strip()
    if not value:
        raise NgrokSetupError('토큰을 읽지 못했어요. 대시보드에서 다시 복사해 주세요.')
    if any(c.isspace() or not c.isprintable() for c in value):
        raise NgrokSetupError('토큰 외의 내용이 포함되어 있어요. 토큰 또는 등록 명령 한 줄만 복사해 주세요.')
    if any(c in value for c in ';|&<>$`'):
        raise NgrokSetupError('등록 명령 한 줄 또는 토큰만 복사해 주세요.')
    return value


def read_token_clipboard():
    """사용자가 복사 후 빈 Enter를 선택했을 때만 읽는다. 내용은 출력하지 않는다."""
    if os.name != 'nt':
        return ''
    try:
        result = subprocess.run(
            ['powershell.exe', '-NoProfile', '-NonInteractive', '-Command',
             '[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new(); Get-Clipboard -Raw'],
            capture_output=True, text=True, encoding='utf-8', timeout=5, check=True)
        return result.stdout
    except (OSError, subprocess.SubprocessError):
        return ''


def config_has_token(config_path):
    """v2/v3 ngrok 설정에서 인증 여부만 확인한다. 값은 출력/반환하지 않는다."""
    import yaml
    path = Path(config_path)
    if not path.exists():
        return False
    try:
        data = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    except (OSError, yaml.YAMLError):
        raise NgrokSetupError('ngrok 사용자 설정을 읽지 못했어요. ngrok config check로 확인해 주세요.') from None
    if not isinstance(data, dict):
        raise NgrokSetupError('ngrok 사용자 설정 형식이 올바르지 않아요.')
    agent = data.get('agent') or {}
    return bool(data.get('authtoken') or (agent.get('authtoken') if isinstance(agent, dict) else None))


def prepare_ngrok(prompt=None, interactive=None, clipboard_reader=None):
    try:
        from pyngrok import conf, ngrok
    except ImportError:
        raise NgrokSetupError('먼저 py -m pip install "pyngrok>=7,<8" 을 실행해 주세요.') from None
    logging.getLogger('pyngrok').setLevel(logging.CRITICAL)
    config = conf.PyngrokConfig(auth_token=os.environ.get('NGROK_AUTHTOKEN'))
    if config.auth_token or config_has_token(conf.get_config_path(config)):
        return config
    if interactive is None:
        interactive = sys.stdin.isatty()
    if not interactive:
        raise NgrokSetupError('ngrok 계정 인증이 필요해요. VS Code 터미널에서 같은 명령을 실행해 토큰을 등록해 주세요.')
    print('ngrok 계정 인증이 필요합니다. https://dashboard.ngrok.com/get-started/your-authtoken', flush=True)
    print('Authtoken 또는 ngrok config add-authtoken ... 명령 한 줄을 붙여넣으세요.', flush=True)
    print('입력 내용은 화면에 표시되지 않습니다.', flush=True)
    if os.name == 'nt':
        print('붙여넣기가 안 되면 복사한 상태에서 그냥 Enter를 누르세요. 클립보드에서 읽습니다.', flush=True)
    for attempt in range(3):
        try:
            raw = (prompt or getpass.getpass)('ngrok Authtoken: ')
        except (EOFError, KeyboardInterrupt):
            raise NgrokSetupError('인증 등록을 취소했어요.') from None
        if not raw.strip() or raw == '\x16':
            raw = (clipboard_reader or read_token_clipboard)()
        try:
            token = parse_auth_token(raw)
            break
        except NgrokSetupError as error:
            if attempt == 2:
                raise
            print(str(error) + ' 다시 입력해 주세요. 취소는 Ctrl+C입니다.', flush=True)
    try:
        ngrok.set_auth_token(token, pyngrok_config=config)
    except Exception:
        # SDK/CLI 예외에 인증값이 포함될 수 있으므로 원문을 출력하지 않는다.
        raise NgrokSetupError('토큰을 저장하지 못했어요. ngrok 사용자 설정을 확인해 주세요.') from None
    print('ngrok 사용자 설정에 인증 정보를 저장했습니다.', flush=True)
    return config


class NgrokLink:
    """현재 미리보기에서 생성한 터널만 종료한다. 다른 ngrok 연결은 유지한다."""

    def __init__(self, config):
        self.config = config
        self.url = None

    def start(self, port):
        from pyngrok import ngrok
        try:
            tunnel = ngrok.connect(addr=f'http://127.0.0.1:{port}', proto='http',
                                   bind_tls=True, inspect=False, pyngrok_config=self.config)
        except Exception as error:
            codes = re.findall(r'ERR_NGROK_\d+', str(error))
            suffix = f' ({codes[0]})' if codes else ''
            raise NgrokSetupError(f'ngrok 연결에 실패했어요{suffix}. 계정 인증과 네트워크를 확인해 주세요.') from None
        self.url = tunnel.public_url
        parts = urlsplit(self.url or '')
        if parts.scheme != 'https' or not parts.hostname or parts.username or parts.password:
            self.close()
            raise NgrokSetupError('휴대폰 카메라에 필요한 HTTPS 주소를 만들지 못했어요.')
        return self.url

    def close(self):
        if self.url:
            from pyngrok import ngrok
            try:
                ngrok.disconnect(self.url, pyngrok_config=self.config)
            finally:
                self.url = None
