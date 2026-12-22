"""Model-free Linux cache, read-ahead and CPU integration tests (standard library only)."""
import ctypes as C
import os
from pathlib import Path
import tempfile
import unittest

LIB = C.CDLL(str(Path(__file__).resolve().parents[1] / "bin/nano/nano_cpu.so"))
I, P, F = C.c_int, C.c_void_p, C.c_float
LIB.nano_io_init.argtypes = [C.POINTER(C.c_char_p), I, I]
LIB.nano_io_set.argtypes = [I, I, I, I, C.c_int64]
LIB.nano_io_fill.argtypes = [P, P, I, I]
LIB.nano_io_where.restype = P
LIB.nano_io_admit.argtypes = [I, I, P]
LIB.nano_layer.argtypes = [I, P, I, P, F]
LIB.nano_layer_multi.argtypes = [I, I, I, P, P, P, P, F]
LIB.nano_token.argtypes = [I, P, P, C.c_uint, P, I, P, I, I, F]
LIB.nano_token_stats.argtypes = [C.POINTER(C.c_double)]
LIB.nano_token_stats.restype = None
SIZE = 2703360


def stats():
    counts = (C.c_int64 * 5)()
    LIB.nano_io_stats(counts)
    return tuple(counts)


class Pager(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(LIB.nano_io_free)
        self.file = Path(tmp.name) / "pàged.bin"
        self.paths = (C.c_char_p * 1)(os.fsencode(self.file))
        LIB.nano_io_layout(SIZE, 2)

    def test_fill_eviction_and_read_errors(self):
        offset = 2**32 + 71
        with self.file.open("wb") as f:
            f.seek(offset)
            f.write(b"x" * SIZE + b"y" * SIZE)
        for _ in range(3):
            self.assertEqual(LIB.nano_io_init(self.paths, 1, 2), 0)
            for i in range(3):
                LIB.nano_io_set(i, 0, 0, 0, offset + i * SIZE)
            self.assertEqual(LIB.nano_io_fill((I * 2)(0, 1), (I * 2)(), 2, 2), 2)
            for layer, byte in enumerate((b"x", b"y")):
                addr = LIB.nano_io_where(layer, 0)
                self.assertTrue(addr)
                self.assertEqual(C.string_at(addr, SIZE), byte * SIZE)
            self.assertEqual(LIB.nano_io_admit(0, 0, None), 0)
            self.assertEqual(LIB.nano_io_admit(3, 0, b"z" * SIZE), 1)
            self.assertFalse(LIB.nano_io_where(1, 0))
            self.assertTrue(LIB.nano_io_where(0, 0))
            self.assertEqual(LIB.nano_io_fill((I * 1)(2), (I * 1)(), 1, 1), -1)
            self.assertFalse(LIB.nano_io_where(2, 0))
            LIB.nano_io_free()

    def test_decode_and_prefill(self):
        # Constant, positive matrices make both dot products nonzero.
        expert = b"\x22" * 1572864 + b"\x78" * 98304
        expert += (b"\x80\x3a\x80\x3a" + b"\x01" * 16 + b"\x55" * 64) * (768 * 16)
        self.assertEqual(len(expert), SIZE)
        self.file.write_bytes(expert * 2)
        self.assertEqual(LIB.nano_io_init(self.paths, 1, 2), 0)
        LIB.nano_cpu_init(2, 8)
        for i in range(2):
            LIB.nano_io_set(i, 0, 0, 0, i * SIZE)
        x = [0.125] * 768
        pack = (F * 1542)(*([0, 1, *x, 0] * 2))
        outputs = (F * 1536)()
        flags = (C.c_uint * 2)(2, 0)
        self.assertEqual(LIB.nano_token(2, (I * 2)(0, 1), flags, 0, pack, 771, outputs, 768, 1, 16), 0)
        self.assertEqual(flags[1], 2)
        timing = (C.c_double * 4)()
        LIB.nano_token_stats(timing)
        wait, expert, stall, stalls = timing
        self.assertGreaterEqual(wait, 0)
        self.assertGreater(expert, 0)
        self.assertTrue(0 <= stall <= expert)
        self.assertTrue(0 <= stalls <= 2)
        LIB.nano_token_stats(timing)
        self.assertEqual(list(timing), [0.0] * 4)
        self.assertGreater(outputs[0], 0)
        self.assertEqual(outputs[:768], outputs[768:])
        reads, hits, pending, ahead, used = stats()
        self.assertEqual((reads, hits + pending, ahead, used), (2, 1, 1, 1))
        warm = (F * 768)()
        self.assertEqual(LIB.nano_layer(0, pack, 1, warm, 16), 0)
        self.assertEqual(warm[:], outputs[:768])
        self.assertEqual(stats()[:2], (2, hits + 1))
        many = (F * (768 * 5))()
        self.assertEqual(LIB.nano_layer_multi(0, 5, 1, (I * 5)(), (F * 5)(*[1] * 5),
                                              (F * len(many))(*(x * 5)), many, 16), 0)
        self.assertEqual(many[:], warm[:] * 5)


if __name__ == "__main__":
    unittest.main()
