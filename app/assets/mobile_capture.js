// Photos stay local until the user explicitly requests server-side inspection.
const find = (role) => element.querySelector(`[data-role="${role}"]`);
const button = (action) => element.querySelector(`[data-action="${action}"]`);
document.body.classList.toggle('fc-capture-page', new URLSearchParams(location.search).get('mode') === 'capture');
let stream = null, photoURL = null, captureTimer = null, expiryTimer = null;
let generation = 0, busy = false, deadline = 0, facing = 'environment', active = false;
let photoBlob = null, submitting = false, submitted = false;
let pendingRequest = null, responseTimer = null;
let statusTimer = null, statusPending = false, statusTimeout = null;
let awaitingPC = false, pcRegistered = false, retryPhoto = false, reviewMessage = '', reviewGuide = null;
let statusMessage = '', statusError = false, recoveryText = '', captureDelay = '0', countdownText = '';
let clientRestored = false;
let deliveryID = null, replacesDelivery = null;
let loadingFile = false, fileGeneration = 0;
const captureToken = new URLSearchParams(location.search).get('token');
const photoKey = captureToken ? `fitcheck:capture-photo:${captureToken}` : null;
const clientKey = `fitcheck:capture-client:${location.pathname}`;
const FRAME_RATIO = 3 / 4;
const MAX_FILE_BYTES = 20 * 1024 * 1024;
const MAX_FILE_PIXELS = 64_000_000;

function forgetSavedPhoto() {
    try { if (photoKey) sessionStorage.removeItem(photoKey); } catch (_) {}
}
function cachePhoto(image) {
    if (!photoKey) return;
    try {
        sessionStorage.setItem(photoKey, JSON.stringify({image, request_id: pendingRequest,
            replaces: replacesDelivery,
            expires_at: Date.now() + Math.max(0, deadline - performance.now())}));
    } catch (_) {
        recovery('사진은 이 화면에 유지돼요. 저장 공간이 부족해 새로고침 전에는 ‘사진 저장’으로 보관해 주세요.');
    }
}
function photoDataURL(blob) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = reject;
        reader.readAsDataURL(blob);
    });
}
async function restorePhoto() {
    if (!photoKey) return;
    const attempt = generation;
    try {
        const saved = JSON.parse(sessionStorage.getItem(photoKey) || 'null');
        if (!saved) return;
        if (saved.expires_at <= Date.now() || !saved.image?.startsWith('data:image/jpeg;base64,')) {
            forgetSavedPhoto(); return;
        }
        const blob = await (await fetch(saved.image)).blob();
        if (attempt !== generation) return;
        photoBlob = blob;
        photoURL = URL.createObjectURL(blob);
        pendingRequest = typeof saved.request_id === 'string' ? saved.request_id : null;
        replacesDelivery = typeof saved.replaces === 'string' ? saved.replaces : null;
        retryPhoto = Boolean(pendingRequest);
        message('등록하려던 사진을 복구했어요. 연결 상태를 확인하고 계속 진행해 주세요.');
        controls();
        checkConnection();
    } catch (_) { forgetSavedPhoto(); }
}

function message(text, error = false) {
    statusMessage = text;
    statusError = error;
    find('status').textContent = text;
    find('status').dataset.error = String(error);
}
function recovery(text = '') {
    recoveryText = text;
    find('recovery').hidden = !text;
    find('recovery-message').textContent = text;
}
function cancelCountdown() {
    clearInterval(captureTimer);
    captureTimer = null;
    find('countdown').hidden = true;
    button('cancel-timer').hidden = true;
    find('delay').disabled = false;
}
function stopCamera() {
    generation++;
    cancelCountdown();
    if (stream) stream.getTracks().forEach(track => track.stop());
    stream = null;
    find('video').srcObject = null;
    busy = false;
}
function discardPhoto(clearSaved = true) {
    if (clearSaved) forgetSavedPhoto();
    if (photoURL) URL.revokeObjectURL(photoURL);
    photoURL = null;
    photoBlob = null;
    submitted = false;
    retryPhoto = false;
    reviewMessage = '';
    reviewGuide = null;
    pendingRequest = null;
    clearTimeout(responseTimer);
    find('preview').removeAttribute('src');
    find('download').removeAttribute('href');
    find('review').hidden = true;
    find('review-guide').removeAttribute('src');
}
function canChangePhoto() {
    // Do not replace an unresolved upload: it may already have reached the PC.
    return active && !busy && !loadingFile && !captureTimer && !submitting
        && !(submitted && !deliveryID) && !(!submitted && pendingRequest && !reviewMessage);
}
function cancelFileLoad() {
    fileGeneration++;
    loadingFile = false;
}
function controls() {
    message(statusMessage, statusError);
    recovery(recoveryText);
    find('delay').value = captureDelay;
    find('delay').disabled = Boolean(captureTimer);
    find('countdown').hidden = !captureTimer;
    find('countdown').textContent = countdownText;
    button('cancel-timer').hidden = !captureTimer;
    const preview = Boolean(photoURL);
    find('video').hidden = preview;
    find('preview').hidden = !preview;
    find('guide').hidden = preview;
    find('placeholder').hidden = preview || Boolean(stream);
    find('live-controls').hidden = preview || submitted;
    find('preview-controls').hidden = !preview;
    find('retake-controls').hidden = !preview && !submitted;
    button('start').hidden = Boolean(stream);
    button('start').disabled = !active || busy || loadingFile;
    button('choose-file').disabled = !canChangePhoto();
    button('choose-file').textContent = loadingFile ? '사진 불러오는 중…'
        : (preview || submitted) ? '다른 사진 파일 선택' : '사진 파일 선택';
    find('file-input').disabled = !canChangePhoto();
    find('camera-selector').hidden = preview || submitted;
    element.querySelectorAll('[data-action="camera"]').forEach(option => {
        option.disabled = !active || busy || loadingFile || Boolean(captureTimer) || preview;
        option.setAttribute('aria-pressed', String(option.dataset.facing === facing));
    });
    button('capture').disabled = !active || busy || loadingFile || !stream || Boolean(captureTimer);
    button('retake').disabled = !canChangePhoto();
    button('retake').textContent = submitted ? '다른 사진 촬영하기' : '다시 찍기';
    button('use').disabled = !active || busy || loadingFile || submitting || submitted || !preview || !navigator.onLine;
    button('use').textContent = submitting ? '사진 전송·검사 중…' : submitted ? '전송 완료'
        : retryPhoto ? '사진 전송 다시 시도' : '이 사진 사용하기';
    button('check-connection').disabled = !navigator.onLine || statusPending;
    button('check-connection').hidden = !active && !awaitingPC;
    find('review').hidden = !reviewMessage;
    find('review-message').textContent = reviewMessage;
    find('review-guide').hidden = !reviewGuide;
    if (reviewGuide) find('review-guide').src = reviewGuide;
    if (preview) {
        find('preview').src = photoURL;
        find('download').href = photoURL;
    } else if (stream && find('video').srcObject !== stream) {
        find('video').srcObject = stream;
        find('video').dataset.mirrored = String((stream.getVideoTracks()[0]?.getSettings().facingMode || facing) === 'user');
        find('video').play().catch(() => {});
    }
}
function expire() {
    cancelFileLoad();
    forgetSavedPhoto();
    active = false;
    submitting = false;
    stopCamera();
    clearInterval(expiryTimer);
    clearTimeout(responseTimer);
    clearInterval(statusTimer);
    find('expiry').textContent = '연결 만료';
    message('연결 시간이 지났어요. PC에서 QR을 다시 만들어 주세요.', true);
    recovery('PC에서 ‘휴대폰으로 촬영하기’를 눌러 새 QR을 만든 뒤 다시 스캔해 주세요. 찍어 둔 사진은 아래에서 저장할 수 있어요.');
    controls();
}
function checkTime() {
    if (!active) return false;
    const seconds = Math.ceil((deadline - performance.now()) / 1000);
    if (seconds <= 0) { expire(); return false; }
    if (submitted) return true;
    find('expiry').textContent = `남은 시간 ${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
    return true;
}
function checkConnection() {
    if ((!active && !awaitingPC) || statusPending || !navigator.onLine || document.hidden) return;
    statusPending = true;
    controls();
    trigger('connection_status', {include_review: !reviewMessage});
    clearTimeout(statusTimeout);
    statusTimeout = setTimeout(() => {
        statusPending = false;
        if (active || awaitingPC) recovery('연결 응답이 늦어지고 있어요. 사진은 이 화면에 유지돼요. 인터넷 연결 후 상태를 다시 확인해 주세요.');
        controls();
    }, 10000);
}
function connectionResult(result) {
    statusPending = false;
    clearTimeout(statusTimeout);
    if (result.state === 'ready' || result.state === 'delivered') {
        // A status response for the previous photo can arrive during a new shot.
        if ((replacesDelivery && result.delivery_id === replacesDelivery)
                || (pendingRequest && result.request_id && pendingRequest !== result.request_id)) {
            controls(); return;
        }
        clearTimeout(responseTimer);
        deliveryID = result.delivery_id;
        replacesDelivery = null;
        submitting = false;
        submitted = true;
        awaitingPC = result.state === 'ready';
        pcRegistered = result.state === 'delivered';
        if (pcRegistered) forgetSavedPhoto();
        if (result.review) reviewMessage = result.review.message;
        if (result.guide) reviewGuide = result.guide;
        find('expiry').textContent = awaitingPC ? '사진 전송 완료' : 'PC 등록 완료';
        message(awaitingPC ? '검사가 완료됐고 사진이 전송됐어요. PC 화면에 등록하고 있어요.'
            : '사진과 검사 결과가 PC 화면에 등록됐어요. PC에서 다음 단계를 진행해 주세요.');
        recovery();
    } else if (result.state === 'closed') {
        cancelFileLoad();
        forgetSavedPhoto();
        clearTimeout(responseTimer);
        clearInterval(statusTimer);
        clearInterval(expiryTimer);
        active = submitting = awaitingPC = false;
        stopCamera();
        find('expiry').textContent = '연결 종료';
        message(result.message || '촬영 연결이 종료됐어요.', true);
        recovery('PC에서 새 QR을 만들고 다시 스캔해 주세요. 촬영한 사진은 이 화면에서 저장할 수 있어요.');
    } else if (!submitted) {
        if (Number.isFinite(result.expires_in)) deadline = performance.now() + result.expires_in * 1000;
        if (!checkTime()) return;
        if (result.state === 'checking') {
            message('사진을 검사하고 있어요. 같은 사진을 다시 전송해도 한 번만 처리해요.');
        } else if (retryPhoto) {
            message('연결을 확인했어요. ‘사진 전송 다시 시도’를 눌러 주세요.');
            recovery();
        }
    }
    controls();
}
function cameraError(error) {
    if (error.name === 'NotAllowedError' || error.name === 'SecurityError')
        return '카메라 사용이 허용되지 않았어요. 브라우저의 카메라 권한을 허용한 뒤 다시 눌러 주세요.';
    if (error.name === 'NotFoundError') return '사용할 수 있는 카메라를 찾지 못했어요.';
    if (error.name === 'NotReadableError') return '카메라를 켤 수 없어요. 다른 앱에서 카메라를 사용 중인지 확인해 주세요.';
    return '카메라를 켜지 못했어요. 다시 시도해 주세요.';
}
function portraitCrop(width, height) {
    // Match the centered object-fit: cover viewport, even for landscape streams.
    const cropWidth = Math.min(width, height * FRAME_RATIO);
    const cropHeight = cropWidth / FRAME_RATIO;
    return { x: (width - cropWidth) / 2, y: (height - cropHeight) / 2,
        width: cropWidth, height: cropHeight };
}
async function startCamera() {
    if (!checkTime() || busy || loadingFile) return;
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
        message('이 주소에서는 카메라를 사용할 수 없어요. HTTPS 공유 링크를 Chrome 또는 Safari에서 열어 주세요.', true);
        return;
    }
    stopCamera();
    discardPhoto();
    recovery();
    const attempt = generation;
    busy = true;
    controls();
    message('카메라를 준비하고 있어요. 사용 권한을 허용해 주세요.');
    try {
        const next = await navigator.mediaDevices.getUserMedia({
            audio: false,
            video: { facingMode: { ideal: facing }, width: { ideal: 1080 },
                height: { ideal: 1440 }, aspectRatio: { ideal: FRAME_RATIO } }
        });
        if (attempt !== generation || !checkTime() || document.hidden) {
            next.getTracks().forEach(track => track.stop());
            return;
        }
        stream = next;
        const video = find('video');
        video.srcObject = stream;
        const actualFacing = stream.getVideoTracks()[0]?.getSettings().facingMode || facing;
        const substituted = actualFacing !== facing;
        if (actualFacing === 'user' || actualFacing === 'environment') facing = actualFacing;
        video.dataset.mirrored = String(actualFacing === 'user');
        await video.play();
        if (attempt !== generation) return;
        if (!video.videoWidth || !video.videoHeight) throw new Error('empty_video');
        // Browsers may ignore ideal aspectRatio; CSS and snapshot share a center crop.
        message(substituted
            ? `선택한 방향의 카메라를 사용할 수 없어 ${facing === 'user' ? '전면' : '후면'} 카메라를 켰어요. 선택 표시를 확인해 주세요.`
            : '머리부터 발끝까지 가이드 안에 맞추고 촬영해 주세요.');
    } catch (error) {
        if (attempt !== generation) return;
        stopCamera();
        message(cameraError(error), true);
        recovery('카메라 권한을 허용하고 다시 시도하거나, ‘사진 파일 선택’으로 저장된 사진을 올릴 수 있어요.');
    } finally {
        if (attempt === generation) busy = false;
        controls();
    }
}
async function selectPhotoFile(file) {
    if (!file || !checkTime() || !canChangePhoto()) return;
    const supported = ['image/jpeg', 'image/png', 'image/webp'].includes(file.type)
        || (!file.type && /\.(jpe?g|png|webp)$/i.test(file.name));
    if (!supported) {
        message('JPG, PNG 또는 WebP 사진을 선택해 주세요. HEIC 사진은 JPG로 변환해 주세요.', true);
        return;
    }
    if (!file.size || file.size > MAX_FILE_BYTES) {
        message('사진은 20MB 이하 파일 한 장을 선택해 주세요.', true);
        return;
    }
    stopCamera();
    loadingFile = true;
    const attempt = ++fileGeneration;
    const sourceURL = URL.createObjectURL(file);
    recovery();
    message('선택한 사진을 불러오고 있어요.');
    controls();
    try {
        const source = new Image();
        source.src = sourceURL;
        // The browser applies JPEG EXIF orientation before drawing. Keep the
        // entire image: cropping an upload could hide missing feet or shoulders.
        await source.decode();
        if (attempt !== fileGeneration || !checkTime()) return;
        if (!source.naturalWidth || !source.naturalHeight) throw new Error('empty_image');
        if (source.naturalWidth * source.naturalHeight > MAX_FILE_PIXELS)
            throw new Error('large_image');
        const scale = Math.min(1, 2048 / Math.max(source.naturalWidth, source.naturalHeight));
        const canvas = document.createElement('canvas');
        canvas.width = Math.max(1, Math.round(source.naturalWidth * scale));
        canvas.height = Math.max(1, Math.round(source.naturalHeight * scale));
        const ctx = canvas.getContext('2d');
        ctx.fillStyle = '#fff';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
        // Normalize to the existing JPEG submission path and strip EXIF/GPS.
        const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.92));
        if (!blob) throw new Error('empty_image');
        const data = await photoDataURL(blob);
        if (attempt !== fileGeneration || !checkTime()) return;
        if (submitted) {
            replacesDelivery = deliveryID;
            submitted = awaitingPC = pcRegistered = false;
        }
        // Commit only after successful decoding; cancel/bad files preserve the
        // previous preview and the already registered PC photo.
        discardPhoto();
        photoBlob = blob;
        photoURL = URL.createObjectURL(blob);
        cachePhoto(data);
        message('사진을 확인하고 ‘이 사진 사용하기’를 눌러 주세요. 선택한 사진 전체를 전송해요.');
    } catch (error) {
        if (attempt !== fileGeneration) return;
        message(error.message === 'large_image'
            ? '사진 해상도가 너무 커요. 6,400만 화소 이하로 줄여 선택해 주세요.'
            : '사진을 읽지 못했어요. 다른 JPG, PNG 또는 WebP 파일을 선택해 주세요.', true);
    } finally {
        URL.revokeObjectURL(sourceURL);
        if (attempt === fileGeneration) {
            loadingFile = false;
            controls();
        }
    }
}
async function snapshot() {
    if (!checkTime() || !stream || busy) return;
    const video = find('video');
    if (!video.videoWidth || !video.videoHeight) return;
    busy = true;
    controls();
    const attempt = generation;
    const crop = portraitCrop(video.videoWidth, video.videoHeight);
    const canvas = document.createElement('canvas');
    // Multiples of 3 and 4 preserve the exact ratio without enlarging the source.
    const unit = Math.floor(Math.min(crop.height, 2048) / 4);
    if (unit < 1) {
        busy = false;
        message('카메라 영상을 준비하고 있어요. 잠시 후 다시 촬영해 주세요.', true);
        controls();
        return;
    }
    canvas.width = unit * 3;
    canvas.height = unit * 4;
    // Only raw camera pixels: no SVG overlay and no mirrored selfie text.
    canvas.getContext('2d').drawImage(video, crop.x, crop.y, crop.width, crop.height,
        0, 0, canvas.width, canvas.height);
    const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.92));
    if (attempt !== generation || !checkTime()) return;
    if (!blob) {
        busy = false;
        message('사진을 만들지 못했어요. 다시 촬영해 주세요.', true);
        controls();
        return;
    }
    discardPhoto();
    photoURL = URL.createObjectURL(blob);
    photoBlob = blob;
    try { cachePhoto(await photoDataURL(blob)); } catch (_) {}
    if (attempt !== generation) { controls(); return; }
    find('preview').src = photoURL;
    find('download').href = photoURL;
    stopCamera();
    message('사진을 확인하고 ‘이 사진 사용하기’를 눌러 주세요. 다시 촬영할 수도 있어요.');
    controls();
}
async function usePhoto() {
    if (!checkTime() || busy || loadingFile || !photoBlob || submitting || submitted || !navigator.onLine) return;
    submitting = true;
    pendingRequest = pendingRequest || crypto.randomUUID();
    const request = pendingRequest;
    reviewMessage = '';
    reviewGuide = null;
    recovery();
    message('사진을 전송하고 촬영 기준에 맞는지 검사하고 있어요.');
    controls();
    try {
        const image = await photoDataURL(photoBlob);
        cachePhoto(image);
        if (!checkTime() || request !== pendingRequest) return;
        // Custom event data goes straight to Python; no public upload/cache file is created.
        trigger('submit_photo', {image, request_id: request, replaces: replacesDelivery});
        responseTimer = setTimeout(() => {
            if (request !== pendingRequest || !submitting) return;
            submitting = false;
            message('응답을 기다리는 시간이 길어졌어요. 연결을 확인하고 다시 시도해 주세요.', true);
            controls();
            retryPhoto = true;
            recovery('찍은 사진은 유지돼요. 연결 상태를 확인하거나 같은 사진을 다시 전송할 수 있어요.');
            checkConnection();
            controls();
        }, 20000);
    } catch (error) {
        submitting = false;
        retryPhoto = true;
        recovery('사진을 다시 찍지 않아도 돼요. 인터넷 연결 후 같은 사진을 다시 전송해 주세요.');
        message('사진을 전송하지 못했어요. 연결을 확인하고 다시 시도해 주세요.', true);
        controls();
    }
}
function receiveResult(result) {
    if (result.request_id !== pendingRequest) { controls(); return; }
    if (pcRegistered) { controls(); return; }
    if (submitted && result.outcome !== 'accepted') { controls(); return; }
    clearTimeout(responseTimer);
    submitting = false;
    const accepted = result.outcome === 'accepted';
    const closed = result.outcome === 'closed';
    if (result.outcome === 'processing') {
        retryPhoto = true;
        message(result.message);
        checkConnection();
        controls();
        return;
    }
    submitted = accepted;
    awaitingPC = accepted && !result.delivered;
    if (accepted) {
        deliveryID = result.delivery_id;
        replacesDelivery = null;
        pcRegistered = Boolean(result.delivered);
        find('expiry').textContent = pcRegistered ? 'PC 등록 완료' : '사진 전송 완료';
    }
    if (closed) {
        active = false;
        clearInterval(expiryTimer);
        find('expiry').textContent = '연결 종료';
    } else if (Number.isFinite(result.expires_in)) {
        deadline = performance.now() + result.expires_in * 1000;
        if (!checkTime()) return;
    }
    const text = result.delivered
        ? '사진과 검사 결과가 PC 화면에 등록됐어요. PC에서 다음 단계를 진행해 주세요.'
        : result.already_ready
        ? '이미 검사한 사진이 서버에 도착했어요. PC 등록 상태를 확인하고 있어요.'
        : accepted
        ? '검사가 완료됐고 사진이 전송됐어요. 연결된 PC의 인물 사진과 사진 검사 결과에 자동으로 표시돼요.'
        : result.message;
    message(text, !accepted);
    reviewMessage = result.message || '';
    if (result.guide) reviewGuide = result.guide;
    if (closed) connectionResult({state: 'closed', message: result.message});
    else if (accepted) {
        recovery();
        checkConnection();
    } else {
        retryPhoto = result.outcome !== 'rejected';
        recovery(result.outcome === 'unavailable' ? '사진 검사를 완료하지 못했어요. 같은 사진으로 다시 시도하거나 다시 찍을 수 있어요.' : '');
    }
    controls();
}
function shoot() {
    if (!checkTime() || !stream || busy || captureTimer) return;
    const delay = Number(find('delay').value);
    if (!delay) { snapshot(); return; }
    const until = performance.now() + delay * 1000;
    let last = null;
    const tick = () => {
        if (!checkTime()) return;
        const left = Math.ceil((until - performance.now()) / 1000);
        if (left <= 0) { cancelCountdown(); snapshot(); return; }
        if (left !== last) countdownText = find('countdown').textContent = String(left);
        last = left;
    };
    find('countdown').hidden = false;
    button('cancel-timer').hidden = false;
    find('delay').disabled = true;
    captureTimer = setInterval(tick, 100);
    tick();
    controls();
}
function selectCamera(nextFacing) {
    if (!checkTime() || busy || captureTimer || photoURL || facing === nextFacing) return;
    if (nextFacing !== 'user' && nextFacing !== 'environment') return;
    facing = nextFacing;
    if (stream) startCamera();
    else {
        controls();
        message(`${facing === 'user' ? '전면' : '후면'} 카메라를 선택했어요. 카메라 켜기를 눌러 주세요.`);
    }
}

function retakePhoto() {
    if (!checkTime() || !canChangePhoto()) return;
    if (submitted) {
        // Keep the old PC photo until this new photo passes inspection. The
        // receipt ID makes replacement explicit, separate from network retries.
        replacesDelivery = deliveryID;
        submitted = awaitingPC = pcRegistered = false;
    }
    startCamera();
}
element.addEventListener('click', event => {
    const target = event.target.closest('[data-action]');
    if (!target || target.disabled) return;
    switch (target.dataset.action) {
        case 'choose-file':
            if (checkTime() && canChangePhoto()) {
                find('file-input').value = '';
                find('file-input').click();
            }
            break;
        case 'start': startCamera(); break;
        case 'camera': selectCamera(target.dataset.facing); break;
        case 'capture': shoot(); break;
        case 'cancel-timer': cancelCountdown(); controls(); break;
        case 'retake': retakePhoto(); break;
        case 'use': usePhoto(); break;
        case 'check-connection': checkConnection(); break;
    }
});
element.addEventListener('change', event => {
    if (event.target.matches('[data-role="delay"]')) captureDelay = event.target.value;
    if (event.target.matches('[data-role="file-input"]')) {
        const file = event.target.files?.[0];
        event.target.value = ''; // Allow selecting the same file after a rejection.
        selectPhotoFile(file);
    }
});
function configure() {
    if (props.value?.kind === 'connection_status') {
        connectionResult(props.value);
        return;
    }
    if (props.value?.kind === 'photo_result') {
        receiveResult(props.value);
        return;
    }
    if (props.value?.client_ticket) {
        try {
            const previous = sessionStorage.getItem(clientKey);
            if (!clientRestored && !props.value.restored) {
                clientRestored = true;
                message('이전 촬영 연결을 복구하고 있어요.');
                trigger('restore_client', {client_ticket: previous || props.value.client_ticket});
                return;
            }
            clientRestored = true;
            sessionStorage.setItem(clientKey, props.value.client_ticket);
        } catch (_) { clientRestored = true; }
    }
    cancelFileLoad();
    stopCamera();
    discardPhoto(false);
    clearInterval(expiryTimer);
    clearInterval(statusTimer);
    clearTimeout(statusTimeout);
    clearTimeout(responseTimer);
    submitting = submitted = false;
    awaitingPC = pcRegistered = statusPending = false;
    deliveryID = replacesDelivery = null;
    pendingRequest = null;
    const config = props.value || {};
    active = Boolean(config.active) && Number.isFinite(config.expires_in) && config.expires_in > 0;
    deadline = performance.now() + (config.expires_in || 0) * 1000;
    find('expiry').textContent = '';
    if (active) {
        message('PC와 연결됐어요. 사진 파일을 선택하거나 카메라로 촬영해 주세요.');
        checkTime();
        expiryTimer = setInterval(checkTime, 1000);
        statusTimer = setInterval(checkConnection, 3000);
        // Restore the pending photo/request before interpreting a server status
        // that may still describe the previously registered photo.
        restorePhoto().finally(checkConnection);
    } else if (config.connected) {
        awaitingPC = true;
        statusTimer = setInterval(checkConnection, 3000);
        message(config.message);
        restorePhoto();
        checkConnection();
    } else {
        message(config.message || 'PC에서 만든 QR로 접속해 주세요.', true);
        recovery('PC에서 ‘휴대폰으로 촬영하기’를 눌러 새 QR을 만들고 다시 스캔해 주세요.');
    }
    controls();
}
watch('value', configure);
configure();
document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
        stopCamera();
        controls();
    } else if (checkTime() && !photoURL && !loadingFile) {
        message('사진 파일을 선택하거나 카메라 켜기를 눌러 계속 진행해 주세요.');
    }
    if (!document.hidden) checkConnection();
});
window.addEventListener('offline', () => {
    clearTimeout(responseTimer);
    clearTimeout(statusTimeout);
    statusPending = false;
    submitting = false;
    retryPhoto = Boolean(photoBlob) && !submitted;
    recovery('인터넷 연결이 끊겼어요. 촬영한 사진은 유지돼요. 연결이 돌아오면 상태를 확인하고 다시 전송할 수 있어요.');
    if (!submitted) message('인터넷 연결을 확인해 주세요.', true);
    controls();
});
window.addEventListener('online', () => {
    checkConnection();
    controls();
});
window.addEventListener('pagehide', () => {
    cancelFileLoad();
    stopCamera();
    discardPhoto(false);
    clearInterval(expiryTimer);
    clearInterval(statusTimer);
    clearTimeout(statusTimeout);
    clearTimeout(responseTimer);
});
