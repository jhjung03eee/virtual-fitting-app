// Confirm browser receipt only after both existing image components have decoded.
let delivery = null, retry = null, generation = 0;
let clientRestored = false;
const clientKey = `fitcheck:capture-client:${location.pathname}`;
async function acknowledge(attempt) {
    if (!delivery || attempt !== generation) return;
    const images = ['#fc-person-photo img', '#fc-photo-guide img'].map(selector => document.querySelector(selector));
    // A temporary failed image request must recover without requiring another photo.
    images.forEach(img => { if (img?.complete && img.naturalWidth === 0) img.src = img.src; });
    if (images.every(img => img?.complete && img.naturalWidth > 0)) {
        try {
            await Promise.all(images.map(img => img.decode()));
            if (attempt === generation && delivery) trigger('delivery_ack', {delivery_id: delivery});
        } catch (_) { /* Images may still be switching to the new values. */ }
    }
    if (attempt === generation && delivery) retry = setTimeout(() => acknowledge(attempt), 2500);
}
function configure() {
    if (props.value?.client_ticket) {
        try {
            const previous = sessionStorage.getItem(clientKey);
            if (!clientRestored && !props.value.restored) {
                clientRestored = true;
                trigger('restore_client', {client_ticket: previous || props.value.client_ticket});
                return;
            }
            clientRestored = true;
            sessionStorage.setItem(clientKey, props.value.client_ticket);
        } catch (_) { clientRestored = true; }
    }
    const next = props.value?.delivery_id || null;
    if (next === delivery) return;
    clearTimeout(retry);
    delivery = next;
    const attempt = ++generation;
    if (delivery) requestAnimationFrame(() => requestAnimationFrame(() => acknowledge(attempt)));
}
watch('value', configure);
configure();
window.addEventListener('pagehide', () => { generation++; clearTimeout(retry); });
