package legalbpe

import (
	"bytes"
	"embed"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io/fs"
	"net/http"
	"strings"
)

//go:embed web
var webFS embed.FS

// WebServer 提供切词演示网页与 JSON API。
type WebServer struct {
	Vocab *Vocab
	Steps []MergeStep
}

// NewWebServer 装载词表与训练步骤（steps 可为 nil，页面将不展示合并历史）。
func NewWebServer(v *Vocab, steps []MergeStep) *WebServer {
	return &WebServer{Vocab: v, Steps: steps}
}

// Handler 返回路由处理器。
func (s *WebServer) Handler() http.Handler {
	mux := http.NewServeMux()
	static, _ := fs.Sub(webFS, "web")
	mux.Handle("GET /", http.FileServer(http.FS(static)))
	mux.HandleFunc("POST /api/encode", s.handleEncode)
	mux.HandleFunc("GET /api/merges", s.handleMerges)
	mux.HandleFunc("GET /api/vocab", s.handleVocab)
	mux.HandleFunc("GET /api/report", s.handleReport)
	return mux
}

type encodeRequest struct {
	Text string `json:"text"`
	// TextB64 可选：提供时以 base64 解码出的原始字节为准（用于经 JSON
	// 无损传输非法 UTF-8 字节）；为空时回退到 Text。
	TextB64          string   `json:"text_b64"`
	AllowedSpecials  []string `json:"allowed_specials"`
	AllowAllSpecials bool     `json:"allow_all_specials"`
}

type encodeResponse struct {
	Pieces    []Piece    `json:"pieces"`
	IDCount   int        `json:"id_count"`
	ByteCount int        `json:"byte_count"`
	RoundTrip bool       `json:"round_trip_ok"`
	IDs       []int      `json:"ids"`
	PreWords  []wordView `json:"pre_words"`
}

type wordView struct {
	Text        string `json:"text"`
	DisplayText string `json:"display_text"`
	TextB64     string `json:"text_b64"`
	Class       string `json:"class"`
}

func (s *WebServer) handleEncode(w http.ResponseWriter, r *http.Request) {
	var req encodeRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "请求体不是合法 JSON: "+err.Error())
		return
	}
	cfg := EncodeConfig{
		AllowedSpecials:  req.AllowedSpecials,
		AllowAllSpecials: req.AllowAllSpecials,
	}
	// 优先用 base64 原始字节（可无损携带非法 UTF-8）；否则用文本字段。
	var raw []byte
	if req.TextB64 != "" {
		decoded, err := base64.StdEncoding.DecodeString(req.TextB64)
		if err != nil {
			writeErr(w, http.StatusBadRequest, "text_b64 不是合法 base64: "+err.Error())
			return
		}
		raw = decoded
	} else {
		raw = []byte(req.Text)
	}
	pieces, err := s.Vocab.Encode(raw, cfg)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	ids := make([]int, len(pieces))
	for i, p := range pieces {
		ids[i] = p.ID
	}
	back, err := s.Vocab.Decode(ids)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	words := s.Vocab.Pre.Split(raw)
	views := make([]wordView, 0, len(words))
	for _, wd := range words {
		views = append(views, wordView{
			Text:        string(wd.Bytes),
			DisplayText: DisplayBytes(wd.Bytes),
			TextB64:     Base64(wd.Bytes),
			Class:       wd.Class,
		})
	}
	resp := encodeResponse{
		Pieces: pieces, IDCount: len(ids), ByteCount: len(raw),
		RoundTrip: bytes.Equal(back, raw), IDs: ids, PreWords: views,
	}
	writeJSON(w, resp)
}

func (s *WebServer) handleMerges(w http.ResponseWriter, r *http.Request) {
	// 支持 ?from=&to= 分页，避免一次推上万步。
	from, to := parseRange(r, len(s.Steps))
	writeJSON(w, map[string]any{
		"total": len(s.Steps),
		"from":  from,
		"to":    to,
		"steps": s.Steps[from:to],
	})
}

func (s *WebServer) handleVocab(w http.ResponseWriter, r *http.Request) {
	type symView struct {
		ID          int    `json:"id"`
		Text        string `json:"text"`
		DisplayText string `json:"display_text"`
		TextB64     string `json:"text_b64"`
		Byte        int    `json:"byte_len"`
	}
	syms := make([]symView, 0, len(s.Vocab.Symbols))
	for id, b := range s.Vocab.Symbols {
		syms = append(syms, symView{
			ID: id, Text: string(b), DisplayText: DisplayBytes(b),
			TextB64: Base64(b), Byte: len(b),
		})
	}
	specials := make([]symView, 0, len(s.Vocab.Specials))
	for i, name := range s.Vocab.Specials {
		specials = append(specials, symView{
			ID: SpecialIDBase + i, Text: name, DisplayText: DisplayBytes([]byte(name)),
			TextB64: Base64([]byte(name)), Byte: len(name),
		})
	}
	writeJSON(w, map[string]any{
		"symbol_count":    len(s.Vocab.Symbols),
		"special_count":   len(s.Vocab.Specials),
		"special_id_base": SpecialIDBase,
		"merge_count":     len(s.Vocab.Merges),
		"specials":        specials,
		"symbols_sample":  syms, // 全量可能很大，前端默认只渲染前 N 个
		"pre_rules":       s.Vocab.Pre.Rules,
		"pre_classes":     s.Vocab.Pre.Classes,
	})
}

func (s *WebServer) handleReport(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, BuildComparisonReport())
}

func parseRange(r *http.Request, total int) (int, int) {
	from, to := 0, total
	if v := r.URL.Query().Get("from"); v != "" {
		if n, err := fmt.Sscanf(v, "%d", &from); err == nil && n == 1 && from >= 0 && from < total {
		} else {
			from = 0
		}
	}
	if v := r.URL.Query().Get("to"); v != "" {
		if n, err := fmt.Sscanf(v, "%d", &to); err == nil && n == 1 && to > from && to <= total {
		} else {
			to = total
		}
	}
	if from > to {
		from = 0
	}
	return from, to
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(v)
}

func writeErr(w http.ResponseWriter, code int, msg string) {
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(map[string]string{"error": strings.TrimSpace(msg)})
}
