package legalbpe

import (
	"fmt"
	"math/rand"
)

// 固定种子的自测语料生成器：混合中英文、数字、法条编号、生僻字、
// 表情符号、全角半角混排、控制字符以及非法 UTF-8 字节序列。
// 给定 seed 输出完全确定，不依赖时间或环境。

const selftestSeed = 20261204

// Corpus 是一组命名语料。
type Corpus struct {
	Name  string
	Texts [][]byte
}

// GenerateSelftestCorpus 生成自测语料（多份文书）。
func GenerateSelftestCorpus() *Corpus {
	rng := rand.New(rand.NewSource(selftestSeed))
	commonHan := []rune("的一是了我不人在他有这个上们来到时大地为子中你说生国年着就那和要她出也得里后自以会家可下而过天去能对小多然于心学么之都好看起发当没成只如事把还用第样道想作种开美总从无情己面最女但现前些所同日手又行意动方期它头经长儿回位分爱老因很给名法间斯知世什两次使身者被高已亲其进此话常与活正感")
	rareHan := []rune("䶮䶴䶵𠀀𠀁𪚥𩷶𫞾𰻞𱁬㐀䶪") // 扩展 A/B/G 生僻字
	latin := []rune("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
	fullWidth := []rune("ＡＢＣＤＥＦＧ０１２３４５６７８９，。；：（）【】")
	emojis := []rune("😀🏛️⚖️📄✅❌👨‍⚖️🇨🇳")
	controls := []rune{'\t', '\n', '\r', 0x00, 0x07, 0x1B, 0x7F}
	legalTemplates := []string{
		"根据《中华人民共和国民法典》第%d条之规定",
		"（%d）京%02d民初%d号",
		"合同编号：HT-%d-%d",
		"甲方应于%d年%d月%d日前支付价款人民币%d元",
		"Article %d: The party shall perform the obligation.",
		"依照刑法第%d条第%d款，判决如下",
	}

	r := func(choices []rune) rune { return choices[rng.Intn(len(choices))] }
	rStr := func(choices []rune, n int) string {
		b := make([]rune, n)
		for i := range b {
			b[i] = r(choices)
		}
		return string(b)
	}

	texts := make([][]byte, 0, 240)
	for d := 0; d < 200; d++ {
		var buf []byte
		// 几段法律模板
		for k := 0; k < 3; k++ {
			tpl := legalTemplates[rng.Intn(len(legalTemplates))]
			buf = append(buf, []byte(renderTemplate(tpl, rng))...)
			buf = append(buf, []byte("。\n")...)
		}
		// 普通中文段落
		buf = append(buf, []byte(rStr(commonHan, 30+rng.Intn(40)))...)
		buf = append(buf, '\n')
		// 英文/数字混合
		buf = append(buf, []byte(rStr(latin, 5+rng.Intn(15)))...)
		buf = append(buf, ' ')
		buf = append(buf, []byte(itoa(rng.Intn(100000)))...)
		buf = append(buf, '\n')
		// 生僻字 + 全角
		buf = append(buf, []byte(rStr(rareHan, 2+rng.Intn(4)))...)
		buf = append(buf, []byte(rStr(fullWidth, 4+rng.Intn(6)))...)
		buf = append(buf, '\n')
		// 表情（含 ZWJ 序列）
		buf = append(buf, []byte(rStr(emojis, 1+rng.Intn(3)))...)
		buf = append(buf, '\n')
		// 控制字符
		for k := 0; k < 3; k++ {
			buf = append(buf, byte(r(controls)))
		}
		buf = append(buf, '\n') // 非法 UTF-8 字节序列：孤立续字节、过长编码残片、0xFF/0xFE、代理项
		bad := [][]byte{{0x80}, {0xC0}, {0xFF}, {0xFE}, {0xED, 0xA0, 0x80}, {0xF4, 0x90, 0x80}}
		for k := 0; k < 4; k++ {
			buf = append(buf, bad[rng.Intn(len(bad))]...)
		}
		texts = append(texts, buf)
	}
	return &Corpus{Name: "selftest", Texts: texts}
}

// GenerateLegalCorpus 生成规模更大的模拟法律语料，用于训练和对比统计。
func GenerateLegalCorpus() *Corpus {
	rng := rand.New(rand.NewSource(selftestSeed + 1))
	han := []rune("的一是了我不人在他有这个上们来到时大地为子中你说生国年着就那和要她出也得里后自以会家可下而过天去能对小多然于心学么之都好看起发当没成只如事把还用第样道想作种开美总从无情己面最女但现前些所同日手又行意动方期它头经长儿回位分爱老因很给名法间斯知世什两次使身者被高已亲其进此话常与活正感合同当事人约定履行义务违约责任赔偿损失解除终止效力争议仲裁诉讼管辖条款")
	templates := []string{
		"根据《中华人民共和国%s法》第%d条之规定，%s行为受法律保护。",
		"（%d）京%02d民初%d号民事判决书",
		"合同编号HT-%d-%d，甲方与乙方就%s事宜达成如下协议。",
		"当事人一方不履行%s义务的，应当承担继续履行、赔偿损失等违约责任。",
		"依照《中华人民共和国刑法》第%d条第%d款，判决如下：",
	}
	texts := make([][]byte, 0, 400)
	for d := 0; d < 400; d++ {
		var buf []byte
		for k := 0; k < 6; k++ {
			tpl := templates[rng.Intn(len(templates))]
			buf = append(buf, []byte(renderLegalTemplate(tpl, rng, han))...)
			buf = append(buf, '\n')
		}
		texts = append(texts, buf)
	}
	return &Corpus{Name: "legal", Texts: texts}
}

// GenerateGenericCorpus 生成“通用领域”语料（英文为主、少量数字），
// 用来训练一个对照用的通用切词器。
func GenerateGenericCorpus() *Corpus {
	rng := rand.New(rand.NewSource(selftestSeed + 2))
	words := []string{"the", "of", "and", "to", "in", "is", "it", "that", "was", "for",
		"model", "data", "system", "user", "network", "training", "language", "token",
		"server", "client", "request", "response", "value", "function", "process",
		"learning", "neural", "general", "corpus", "segment", "word", "text"}
	texts := make([][]byte, 0, 300)
	for d := 0; d < 300; d++ {
		var buf []byte
		for k := 0; k < 40; k++ {
			buf = append(buf, words[rng.Intn(len(words))]...)
			if rng.Intn(6) == 0 {
				buf = append(buf, itoa(rng.Intn(1000))...)
			}
			buf = append(buf, ' ')
		}
		buf = append(buf, '\n')
		texts = append(texts, buf)
	}
	return &Corpus{Name: "generic", Texts: texts}
}

// renderTemplate 按模板里的动词依次填随机数/固定宽度数字。
func renderTemplate(tpl string, rng *rand.Rand) string {
	args := []any{}
	for i := 0; i < len(tpl); i++ {
		if tpl[i] == '%' {
			j := i + 1
			for j < len(tpl) && tpl[j] != 'd' && tpl[j] != 's' {
				j++
			}
			if j < len(tpl) && tpl[j] == 'd' {
				args = append(args, rng.Intn(9000)+10)
			}
			i = j
		}
	}
	return fmt.Sprintf(tpl, args...)
}

// renderLegalTemplate 同时支持 %s（随机汉字词）与 %d。
func renderLegalTemplate(tpl string, rng *rand.Rand, han []rune) string {
	args := []any{}
	for i := 0; i < len(tpl); i++ {
		if tpl[i] == '%' {
			j := i + 1
			for j < len(tpl) && tpl[j] != 'd' && tpl[j] != 's' {
				j++
			}
			switch tpl[j] {
			case 'd':
				args = append(args, rng.Intn(9000)+10)
			case 's':
				n := 4 + rng.Intn(6)
				b := make([]rune, n)
				for k := range b {
					b[k] = han[rng.Intn(len(han))]
				}
				args = append(args, string(b))
			}
			i = j
		}
	}
	return fmt.Sprintf(tpl, args...)
}

// itoa 不依赖 strconv，保持生成路径简单确定。
func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}
