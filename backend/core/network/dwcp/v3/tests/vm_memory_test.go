package tests

import "math/rand/v2"

// vmMemoryImage returns size bytes laid out like guest RAM: 4 KiB pages of
// which three in four are zero (free or ballooned memory) and the rest hold
// incompressible data. Real VM memory compresses because of such pages;
// crypto/rand data never does, so tests asserting that compression shrinks a
// payload must not feed it pure random bytes.
func vmMemoryImage(size int, seed uint64) []byte {
	const page = 4096
	buf := make([]byte, size)
	r := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	for off := 0; off < size; off += page {
		if (off/page)%4 != 3 {
			continue
		}
		end := min(off+page, size)
		for i := off; i < end; i += 8 {
			v := r.Uint64()
			for j := 0; j < 8 && i+j < end; j++ {
				buf[i+j] = byte(v >> (8 * j))
			}
		}
	}
	return buf
}
