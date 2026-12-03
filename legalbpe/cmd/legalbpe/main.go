package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"

	"legalbpe"
)

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	var err error
	switch os.Args[1] {
	case "train":
		err = cmdTrain(os.Args[2:])
	case "encode":
		err = cmdEncode(os.Args[2:])
	case "decode":
		err = cmdDecode(os.Args[2:])
	case "web":
		err = cmdWeb(os.Args[2:])
	case "report":
		err = cmdReport(os.Args[2:])
	case "selftest":
		err = cmdSelftest(os.Args[2:])
	default:
		usage()
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "错误:", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprint(os.Stderr, `legalbpe —— 法律文书字节级 BPE 子词切分器

用法:
  legalbpe train    -corpus 目录或文件 [-out vocab.json] [-size 3000] [-specials a,b,c]
  legalbpe encode   -vocab vocab.json [-in 文本文件] [-specials a,b] [-all-specials]
  legalbpe decode   -vocab vocab.json -in 编号文件(每行一个 JSON 数组)
  legalbpe report   [-size 3000]                输出法律/通用切词器编号用量对比
  legalbpe web      [-vocab vocab.json] [-addr :8080]
  legalbpe selftest                              生成固定种子语料并打印自测报告
`)
}

// cmdTrain 从语料文件/目录训练词表，并把训练步骤一并落盘。
func cmdTrain(args []string) error {
	fs := flag.NewFlagSet("train", flag.ExitOnError)
	corpusPath := fs.String("corpus", "", "语料文件或目录（目录下所有 .txt）")
	out := fs.String("out", "vocab.json", "输出词表路径")
	size := fs.Int("size", 3000, "目标词表大小（普通符号数，含 256 个基础字节）")
	specials := fs.String("specials", "", "逗号分隔的特殊标记")
	stepsOut := fs.String("steps", "merges.json", "训练步骤输出路径")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *corpusPath == "" {
		return fmt.Errorf("缺少 -corpus")
	}
	texts, err := readCorpus(*corpusPath)
	if err != nil {
		return err
	}
	cfg := legalbpe.TrainConfig{VocabSize: *size}
	if *specials != "" {
		cfg.Specials = splitCSV(*specials)
	}
	v, steps, err := legalbpe.Train(texts, cfg)
	if err != nil {
		return err
	}
	if err := v.Save(*out); err != nil {
		return err
	}
	if err := writeJSON(*stepsOut, steps); err != nil {
		return err
	}
	fmt.Printf("训练完成：%d 份文书，%d 步合并，词表大小 %d（普通 %d + 特殊 %d）\n词表已写入 %s，训练步骤写入 %s\n",
		len(texts), len(steps), v.Size(), len(v.Symbols), len(v.Specials), *out, *stepsOut)
	return nil
}

// cmdEncode 编码文本，输出 JSON：片段、编号、是否特殊标记，并校验可逆。
func cmdEncode(args []string) error {
	fs := flag.NewFlagSet("encode", flag.ExitOnError)
	vocabPath := fs.String("vocab", "vocab.json", "词表路径")
	in := fs.String("in", "", "文本文件，缺省读标准输入")
	specials := fs.String("specials", "", "允许识别的特殊标记（逗号分隔）")
	allSpecials := fs.Bool("all-specials", false, "识别全部已声明特殊标记")
	if err := fs.Parse(args); err != nil {
		return err
	}
	v, err := legalbpe.Load(*vocabPath)
	if err != nil {
		return err
	}
	text, err := readInput(*in)
	if err != nil {
		return err
	}
	cfg := legalbpe.EncodeConfig{AllowAllSpecials: *allSpecials}
	if *specials != "" {
		cfg.AllowedSpecials = splitCSV(*specials)
	}
	pieces, err := v.Encode(text, cfg)
	if err != nil {
		return err
	}
	ids := make([]int, len(pieces))
	for i, p := range pieces {
		ids[i] = p.ID
	}
	back, err := v.Decode(ids)
	if err != nil {
		return err
	}
	out := struct {
		Pieces    []legalbpe.Piece `json:"pieces"`
		IDs       []int            `json:"ids"`
		IDCount   int              `json:"id_count"`
		ByteCount int              `json:"byte_count"`
		RoundTrip bool             `json:"round_trip_ok"`
	}{pieces, ids, len(ids), len(text), string(back) == string(text)}
	enc := json.NewEncoder(os.Stdout)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	return enc.Encode(out)
}

// cmdDecode 读取 JSON 编号数组并还原文本。
func cmdDecode(args []string) error {
	fs := flag.NewFlagSet("decode", flag.ExitOnError)
	vocabPath := fs.String("vocab", "vocab.json", "词表路径")
	in := fs.String("in", "", "编号 JSON 文件，缺省读标准输入")
	if err := fs.Parse(args); err != nil {
		return err
	}
	v, err := legalbpe.Load(*vocabPath)
	if err != nil {
		return err
	}
	data, err := readInput(*in)
	if err != nil {
		return err
	}
	var ids []int
	if err := json.Unmarshal(data, &ids); err != nil {
		return fmt.Errorf("编号文件应为 JSON 数组: %w", err)
	}
	text, err := v.Decode(ids)
	if err != nil {
		return err
	}
	_, err = os.Stdout.Write(text)
	return err
}

// cmdReport 输出对比统计。
func cmdReport(args []string) error {
	fs := flag.NewFlagSet("report", flag.ExitOnError)
	_ = fs.Int("size", 3000, "词表大小（当前报告使用包内固定配置）")
	if err := fs.Parse(args); err != nil {
		return err
	}
	r := legalbpe.BuildComparisonReport()
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(r)
}

// cmdSelftest 生成固定种子语料，训练并打印自测结论。
func cmdSelftest(args []string) error {
	fs := flag.NewFlagSet("selftest", flag.ExitOnError)
	outDir := fs.String("out", "selftest-out", "产物目录")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if err := os.MkdirAll(*outDir, 0o755); err != nil {
		return err
	}
	return legalbpe.RunSelfTest(*outDir)
}

// cmdWeb 启动演示网页。未提供词表时，用固定种子语料现场训练一个。
func cmdWeb(args []string) error {
	fs := flag.NewFlagSet("web", flag.ExitOnError)
	vocabPath := fs.String("vocab", "", "词表路径；缺省时用内置固定种子语料训练")
	stepsPath := fs.String("steps", "", "训练步骤 JSON 路径；缺省随内置训练生成")
	addr := fs.String("addr", ":8080", "监听地址")
	if err := fs.Parse(args); err != nil {
		return err
	}
	var v *legalbpe.Vocab
	var steps []legalbpe.MergeStep
	if *vocabPath != "" {
		var err error
		v, err = legalbpe.Load(*vocabPath)
		if err != nil {
			return err
		}
		if *stepsPath != "" {
			data, err := os.ReadFile(*stepsPath)
			if err != nil {
				return err
			}
			if err := json.Unmarshal(data, &steps); err != nil {
				return err
			}
		}
	} else {
		fmt.Println("未指定 -vocab，使用内置固定种子法律语料现场训练演示词表……")
		corpus := legalbpe.GenerateLegalCorpus()
		var err error
		v, steps, err = legalbpe.Train(corpus.Texts, legalbpe.TrainConfig{
			VocabSize: 2000,
			Specials:  []string{"<|para_sep|>", "<|clause_start|>"},
		})
		if err != nil {
			return err
		}
		fmt.Printf("演示词表训练完成：%d 步合并\n", len(steps))
	}
	srv := legalbpe.NewWebServer(v, steps)
	fmt.Printf("网页已启动：打开 http://localhost%s （Ctrl-C 退出）\n", *addr)
	return http.ListenAndServe(*addr, srv.Handler())
}

func readCorpus(path string) ([][]byte, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	var paths []string
	if info.IsDir() {
		entries, err := os.ReadDir(path)
		if err != nil {
			return nil, err
		}
		for _, e := range entries {
			if !e.IsDir() && (filepath.Ext(e.Name()) == ".txt" || filepath.Ext(e.Name()) == ".md") {
				paths = append(paths, filepath.Join(path, e.Name()))
			}
		}
	} else {
		paths = []string{path}
	}
	var texts [][]byte
	for _, p := range paths {
		b, err := os.ReadFile(p)
		if err != nil {
			return nil, err
		}
		texts = append(texts, b)
	}
	if len(texts) == 0 {
		return nil, fmt.Errorf("目录 %s 下没有 .txt/.md 语料", path)
	}
	return texts, nil
}

func readInput(path string) ([]byte, error) {
	if path == "" {
		return readAll(os.Stdin)
	}
	return os.ReadFile(path)
}

func readAll(f *os.File) ([]byte, error) {
	return io.ReadAll(f)
}

func splitCSV(s string) []string {
	var out []string
	start := 0
	for i := 0; i <= len(s); i++ {
		if i == len(s) || s[i] == ',' {
			if i > start {
				out = append(out, s[start:i])
			}
			start = i + 1
		}
	}
	return out
}

func writeJSON(path string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}
