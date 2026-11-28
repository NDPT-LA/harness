# Harness — tự xây agent harness từ con số 0

Repo học tập: vừa học vừa làm một **agent harness** (vòng lặp agent + tools + quyền + quan sát) trên **Claude Messages API**, rồi phát triển dần thành một **hệ thống agentic AI** (multi-agent, memory, eval).

Không dùng framework (LangChain, CrewAI…) — mọi thứ tự viết để hiểu bên trong agent hoạt động thế nào.

## Harness là gì?

Model chỉ biết sinh văn bản. **Harness** là phần code bao quanh model, biến nó thành agent:

```
          ┌──────────────────────── harness ────────────────────────┐
 task ──▶ │ context (system, history) ─▶ MODEL ─▶ tool_use?          │
          │        ▲                              │ yes              │
          │        │                              ▼                  │
          │   tool_result ◀── run tool ◀── approval / sandbox        │
          │                                       │ no               │
          │   trace (JSONL), usage, max_turns     ▼                  │
          └──────────────────────────────────── answer ──────────────┘
```

## Cấu trúc

| File | Nội dung |
|---|---|
| [src/harness/agent.py](src/harness/agent.py) | Vòng lặp agent: stop reasons, tool calls song song, giới hạn turn |
| [src/harness/tools/base.py](src/harness/tools/base.py) | `Tool` + `ToolRegistry`, validate input bằng pydantic |
| [src/harness/tools/builtin.py](src/harness/tools/builtin.py) | `list_dir`, `read_file`, `write_file`, `run_shell` — khoá trong workspace |
| [src/harness/trace.py](src/harness/trace.py) | Ghi mọi sự kiện ra `runs/*.jsonl` |
| [src/harness/cli.py](src/harness/cli.py) | REPL tương tác, hỏi duyệt trước khi ghi file / chạy lệnh |
| [tests/](tests/) | Test offline với fake client — không tốn tiền API |
| [docs/roadmap.md](docs/roadmap.md) | **Lộ trình học + bài tập từng bước** |

## Chạy thử

```bash
uv sync
uv run pytest              # chạy offline, không cần API key

export ANTHROPIC_API_KEY=sk-ant-...   # hoặc: ant auth login
uv run harness --workspace ./sandbox
```

Ví dụ: `you> tạo file fizzbuzz.py, viết test bằng pytest rồi chạy test`

## Model & cấu hình mặc định

- Model `claude-opus-5-5`, adaptive thinking, `effort: high`
- Prompt caching tự động (`cache_control` cấp request)
- Server-side refusal fallback (`fallbacks: "default"`, beta) — tắt bằng `AgentConfig(use_fallbacks=False)`

## Lộ trình

Xem [docs/roadmap.md](docs/roadmap.md). Tóm tắt:

0. ✅ Lõi: vòng lặp agent + tools + approval + trace
1. Streaming & UX
2. Quản lý context (compaction, context editing)
3. Bảo mật & sandbox
4. Memory dài hạn
5. Sub-agents / multi-agent
6. Eval — đo xem agent có tốt lên thật không
7. So sánh với Tool Runner, Claude Agent SDK, Managed Agents

## License

MIT
