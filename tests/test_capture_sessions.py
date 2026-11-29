"""QR 연결 격리·만료·동시 요청 검증. 실제 사진, Gradio, GPU 없이 실행한다."""
from concurrent.futures import ThreadPoolExecutor
import os
import sys
import threading
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'app'))

from capture_sessions import CaptureSessionError, CaptureSessions  # noqa: E402


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class TestCaptureSessions(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.store = CaptureSessions(clock=self.clock)

    def assert_error(self, code, func, *args):
        with self.assertRaises(CaptureSessionError) as caught:
            func(*args)
        self.assertEqual(caught.exception.code, code)

    def test_lifecycle_delivers_once(self):
        ticket = self.store.create('pc-a')
        self.assertEqual(ticket.expires_in, 600)
        self.assertEqual(self.store.status(ticket.token, 'pc-a').state, 'waiting')
        self.assertIsNone(self.store.take_photo(ticket.token, 'pc-a'))
        self.assertEqual(self.store.connect(ticket.token, 'phone-a').state, 'connected')
        self.assertIsNone(self.store.take_photo(ticket.token, 'pc-a'))
        self.assertEqual(self.store.submit_photo(ticket.token, 'phone-a', b'photo-a').state, 'ready')
        self.assertEqual(self.store.take_photo(ticket.token, 'pc-a'), b'photo-a')
        self.assert_error('invalid_session', self.store.take_photo, ticket.token, 'pc-a')
        self.assert_error('invalid_session', self.store.connect, ticket.token, 'phone-a')
        self.assert_error('invalid_session', self.store.submit_photo, ticket.token, 'phone-a', b'again')

    def test_two_pcs_receive_only_their_own_photos(self):
        a = self.store.create('pc-a').token
        b = self.store.create('pc-b').token
        self.assertNotEqual(a, b)
        self.store.connect(a, 'phone-a')
        self.store.connect(b, 'phone-b')
        self.store.submit_photo(b, 'phone-b', b'photo-b')
        self.store.submit_photo(a, 'phone-a', b'photo-a')
        for func in (self.store.status, self.store.take_photo, self.store.cancel):
            self.assert_error('invalid_session', func, a, 'pc-b')
            self.assert_error('invalid_session', func, b, 'pc-a')
        self.assertEqual(self.store.take_photo(b, 'pc-b'), b'photo-b')
        self.assertEqual(self.store.take_photo(a, 'pc-a'), b'photo-a')

    def test_reissue_retires_previous_photo_and_late_requests(self):
        old = self.store.create('pc-a').token
        self.store.connect(old, 'phone-a')
        self.store.submit_photo(old, 'phone-a', b'old-photo')
        new = self.store.create('pc-a').token
        self.assertNotEqual(old, new)
        self.assert_error('invalid_session', self.store.take_photo, old, 'pc-a')
        self.assert_error('invalid_session', self.store.submit_photo, old, 'phone-a', b'late-photo')
        self.assertFalse(self.store.cancel(old, 'pc-a'))
        self.assertEqual(self.store.status(new, 'pc-a').state, 'waiting')

    def test_expiry_boundary_applies_to_all_operations(self):
        for operation in ('connect', 'submit', 'status', 'take'):
            with self.subTest(operation=operation):
                token = self.store.create('pc-a').token
                self.store.connect(token, 'phone-a')
                self.clock.now += 600
                calls = {
                    'connect': (self.store.connect, token, 'phone-a'),
                    'submit': (self.store.submit_photo, token, 'phone-a', b'photo'),
                    'status': (self.store.status, token, 'pc-a'),
                    'take': (self.store.take_photo, token, 'pc-a'),
                }
                self.assert_error('invalid_session', *calls[operation])

    def test_polling_and_upload_do_not_extend_lifetime(self):
        token = self.store.create('pc-a').token
        self.clock.now += 599
        self.assertEqual(self.store.connect(token, 'phone-a').expires_in, 1)
        self.assertEqual(self.store.submit_photo(token, 'phone-a', b'photo').expires_in, 1)
        self.assertEqual(self.store.status(token, 'pc-a').expires_in, 1)
        self.clock.now += 1
        self.assert_error('invalid_session', self.store.take_photo, token, 'pc-a')

    def test_cleanup_removes_expired_photos_and_keeps_live_connection(self):
        old = self.store.create('pc-a').token
        self.store.connect(old, 'phone-a')
        self.store.submit_photo(old, 'phone-a', b'photo')
        self.clock.now += 300
        live = self.store.create('pc-b').token
        self.clock.now += 300
        self.assertEqual(self.store.cleanup_expired(), 1)
        self.assertEqual(self.store.cleanup_expired(), 0)
        self.assert_error('invalid_session', self.store.take_photo, old, 'pc-a')
        self.assertEqual(self.store.status(live, 'pc-b').expires_in, 300)

    def test_cancel_is_idempotent_and_blocks_late_upload(self):
        token = self.store.create('pc-a').token
        self.store.connect(token, 'phone-a')
        self.assertTrue(self.store.cancel(token, 'pc-a'))
        self.assertFalse(self.store.cancel(token, 'pc-a'))
        self.assert_error('invalid_session', self.store.submit_photo, token, 'phone-a', b'photo')

    def test_same_phone_can_reconnect_but_other_phone_cannot(self):
        token = self.store.create('pc-a').token
        self.store.connect(token, 'phone-a')
        self.assertEqual(self.store.connect(token, 'phone-a').state, 'connected')
        self.assert_error('already_connected', self.store.connect, token, 'phone-b')
        self.store.submit_photo(token, 'phone-a', b'photo')
        self.assertEqual(self.store.connect(token, 'phone-a').state, 'ready')

    def test_upload_requires_the_connected_phone(self):
        token = self.store.create('pc-a').token
        self.assert_error('not_connected', self.store.submit_photo, token, 'phone-a', b'photo')
        self.store.connect(token, 'phone-a')
        self.assert_error('not_connected', self.store.submit_photo, token, 'phone-b', b'photo')
        self.assertEqual(self.store.status(token, 'pc-a').state, 'connected')

    def test_duplicate_upload_does_not_replace_photo(self):
        token = self.store.create('pc-a').token
        self.store.connect(token, 'phone-a')
        self.store.submit_photo(token, 'phone-a', b'first')
        self.assert_error('already_submitted', self.store.submit_photo, token, 'phone-a', b'second')
        self.assertEqual(self.store.take_photo(token, 'pc-a'), b'first')

    def test_invalid_or_oversized_data_leaves_connection_usable(self):
        store = CaptureSessions(max_photo_bytes=5, clock=self.clock)
        token = store.create('pc-a').token
        store.connect(token, 'phone-a')
        for invalid in (None, '', b'', bytearray(b'photo')):
            with self.subTest(invalid=invalid):
                self.assert_error('invalid_photo', store.submit_photo, token, 'phone-a', invalid)
        self.assert_error('photo_too_large', store.submit_photo, token, 'phone-a', b'123456')
        store.submit_photo(token, 'phone-a', b'12345')
        self.assertEqual(store.take_photo(token, 'pc-a'), b'12345')

    def test_capacity_allows_reissue_and_expired_slots_are_reclaimed(self):
        store = CaptureSessions(max_sessions=1, clock=self.clock)
        old = store.create('pc-a').token
        self.assert_error('capacity', store.create, 'pc-b')
        new = store.create('pc-a').token
        self.assertNotEqual(old, new)
        self.clock.now += 600
        self.assertEqual(store.create('pc-b').expires_in, 600)

    def test_consumption_or_cancellation_frees_capacity(self):
        store = CaptureSessions(max_sessions=1, clock=self.clock)
        a = store.create('pc-a').token
        store.connect(a, 'phone-a')
        store.submit_photo(a, 'phone-a', b'photo')
        store.take_photo(a, 'pc-a')
        b = store.create('pc-b').token
        self.assertTrue(store.cancel(b, 'pc-b'))
        self.assertEqual(store.create('pc-c').expires_in, 600)

    def test_invalid_client_ids_are_rejected(self):
        token = self.store.create('pc-a').token
        for invalid in (None, '', ' ', 0):
            with self.subTest(invalid=invalid):
                self.assert_error('invalid_client', self.store.create, invalid)
                self.assert_error('invalid_client', self.store.connect, token, invalid)
                self.assert_error('invalid_client', self.store.submit_photo, token, invalid, b'photo')
                for func in (self.store.status, self.store.take_photo, self.store.cancel):
                    self.assert_error('invalid_client', func, token, invalid)

    def test_unknown_tokens_are_rejected(self):
        for token in (None, '', [], 'unknown'):
            with self.subTest(token=token):
                self.assert_error('invalid_session', self.store.status, token, 'pc-a')
                self.assert_error('invalid_session', self.store.connect, token, 'phone-a')

    def test_secrets_are_not_in_repr_or_errors(self):
        ticket = self.store.create('pc-a')
        self.assertNotIn(ticket.token, repr(ticket))
        try:
            self.store.status(ticket.token, 'pc-b')
        except CaptureSessionError as error:
            self.assertNotIn(ticket.token, str(error))
            self.assertNotIn('pc-a', str(error))
        else:
            self.fail('다른 PC의 연결 조회가 허용됨')

    def test_invalid_limits_are_rejected(self):
        for kwargs in ({'ttl_seconds': 0}, {'ttl_seconds': -1}, {'ttl_seconds': float('nan')},
                       {'ttl_seconds': float('inf')}, {'max_sessions': 0},
                       {'max_sessions': 1.5}, {'max_photo_bytes': -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                CaptureSessions(**kwargs)

    def test_pending_pc_delivery_survives_a_lost_response_until_acknowledged(self):
        token = self.store.create('pc-a').token
        self.store.connect(token, 'phone-a')
        review = {'outcome': 'accepted', 'message': 'checked'}
        self.store.submit_photo(token, 'phone-a', b'photo', review, b'guide')
        first = self.store.peek_result(token, 'pc-a')
        retry = self.store.peek_result(token, 'pc-a')
        self.assertEqual(first, retry)
        self.assertTrue(first.delivery_id)
        self.assertEqual(self.store.mobile_report(token, 'phone-a')[0].state, 'ready')
        self.assertTrue(self.store.acknowledge(token, 'pc-a', first.delivery_id))
        self.assertTrue(self.store.acknowledge(token, 'pc-a', first.delivery_id))
        self.assertIsNone(self.store.peek_result(token, 'pc-a'))
        status, saved_review, guide = self.store.mobile_report(token, 'phone-a')
        self.assertEqual(status.state, 'delivered')
        self.assertEqual(saved_review, review)
        self.assertIsNone(guide)
        self.assert_error('already_submitted', self.store.submit_photo, token, 'phone-a', b'duplicate')

    def test_pc_ack_checks_owner_receipt_and_expiry(self):
        token = self.store.create('pc-a').token
        self.store.connect(token, 'phone-a')
        self.store.submit_photo(token, 'phone-a', b'photo')
        delivery = self.store.peek_result(token, 'pc-a')
        self.assert_error('invalid_session', self.store.acknowledge, token, 'pc-b', delivery.delivery_id)
        self.assert_error('stale_delivery', self.store.acknowledge, token, 'pc-a', 'different')
        self.assert_error('not_connected', self.store.mobile_report, token, 'phone-b')
        self.assertIsNotNone(self.store.peek_result(token, 'pc-a'))
        self.clock.now += 600
        self.assert_error('invalid_session', self.store.acknowledge, token, 'pc-a', delivery.delivery_id)

    def test_duplicate_submission_claims_only_one_check_and_failure_releases_it(self):
        token = self.store.create('pc-a').token
        self.store.connect(token, 'phone-a')
        self.assertTrue(self.store.begin_submission(token, 'phone-a', 'first')[0])
        claimed, status = self.store.begin_submission(token, 'phone-a', 'retry')
        self.assertFalse(claimed)
        self.assertEqual(status.state, 'checking')
        self.store.end_submission(token, 'phone-a', 'wrong-id')
        self.assertEqual(self.store.mobile_status(token, 'phone-a').state, 'checking')
        self.store.end_submission(token, 'phone-a', 'first')
        self.assertTrue(self.store.begin_submission(token, 'phone-a', 'retry')[0])

    def test_new_qr_blocks_old_ack_and_does_not_clear_new_result(self):
        old = self.store.create('pc-a').token
        self.store.connect(old, 'phone-a')
        self.store.submit_photo(old, 'phone-a', b'old')
        old_id = self.store.peek_result(old, 'pc-a').delivery_id
        new = self.store.create('pc-a').token
        self.store.connect(new, 'phone-a')
        self.store.submit_photo(new, 'phone-a', b'new')
        self.assert_error('invalid_session', self.store.acknowledge, old, 'pc-a', old_id)
        self.assert_error('stale_delivery', self.store.acknowledge, new, 'pc-a', old_id)
        self.assertEqual(self.store.peek_result(new, 'pc-a').photo, b'new')

    def race(self, *calls):
        barrier = threading.Barrier(len(calls))

        def invoke(call):
            barrier.wait(timeout=5)
            try:
                return 'ok', call()
            except CaptureSessionError as error:
                return error.code, None

        with ThreadPoolExecutor(max_workers=len(calls)) as pool:
            return list(pool.map(invoke, calls))

    def test_simultaneous_phones_cannot_both_claim_one_qr(self):
        token = self.store.create('pc-a').token
        results = self.race(lambda: self.store.connect(token, 'phone-a'),
                            lambda: self.store.connect(token, 'phone-b'))
        self.assertCountEqual([code for code, _ in results], ['ok', 'already_connected'])
        winner = 'phone-a' if results[0][0] == 'ok' else 'phone-b'
        self.store.submit_photo(token, winner, b'winner-photo')
        self.assertEqual(self.store.take_photo(token, 'pc-a'), b'winner-photo')

    def test_simultaneous_uploads_accept_only_one_photo(self):
        token = self.store.create('pc-a').token
        self.store.connect(token, 'phone-a')
        results = self.race(lambda: self.store.submit_photo(token, 'phone-a', b'first'),
                            lambda: self.store.submit_photo(token, 'phone-a', b'second'))
        self.assertCountEqual([code for code, _ in results], ['ok', 'already_submitted'])
        expected = b'first' if results[0][0] == 'ok' else b'second'
        self.assertEqual(self.store.take_photo(token, 'pc-a'), expected)

    def test_simultaneous_pc_polls_deliver_only_once(self):
        token = self.store.create('pc-a').token
        self.store.connect(token, 'phone-a')
        self.store.submit_photo(token, 'phone-a', b'photo')
        results = self.race(lambda: self.store.take_photo(token, 'pc-a'),
                            lambda: self.store.take_photo(token, 'pc-a'))
        self.assertCountEqual(results, [('ok', b'photo'), ('invalid_session', None)])

    def test_simultaneous_reissue_keeps_only_one_active_qr(self):
        results = self.race(lambda: self.store.create('pc-a'), lambda: self.store.create('pc-a'))
        active = []
        for code, ticket in results:
            self.assertEqual(code, 'ok')
            try:
                self.store.status(ticket.token, 'pc-a')
                active.append(ticket.token)
            except CaptureSessionError as error:
                self.assertEqual(error.code, 'invalid_session')
        self.assertEqual(len(active), 1)


if __name__ == '__main__':
    unittest.main()
