package legalbpe

import (
	"encoding/json"
	"math/rand"
)

func jsonMarshalIndent(v any) ([]byte, error) {
	return json.MarshalIndent(v, "", "  ")
}

// newDeterministicRNG 返回固定种子随机源，供边界测试生成可复现的随机字节。
func newDeterministicRNG() *rand.Rand {
	return rand.New(rand.NewSource(selftestSeed + 77))
}

// equalInts 比较两个整型切片是否完全相同。
func equalInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
