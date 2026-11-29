# app.py - Gradio demo for the fintech support assistant
import argparse
import gradio as gr

EXAMPLES = [
    ["My card still has not arrived, it has been two weeks."],
    ["Someone used my card for a payment I never made!"],
    ["Why was I charged a fee on my transfer?"],
    ["How do I top up my account with cash?"],
    ["I forgot my passcode and cannot log in."],
    ["What is the capital of France?"],
]


def build_app(bot, default_thr=0.45, default_agree=0.8):
    modes = ["hybrid", "rag", "llm", "retrieval"] if bot.model is not None else ["retrieval"]

    def respond(question, mode, min_sim):
        if not question or not question.strip():
            return "", "", []
        r = bot.answer(question, mode=mode, k=5, min_sim=min_sim, agree_sim=default_agree)
        info = "Detected intent: **%s**  |  top similarity: **%.2f**" % (r["intent"], r["top_sim"])
        info += "  |  source: %s" % r["source"]
        if r["out_of_scope"]:
            info += "  |  below threshold, treated as out of scope"
        rows = [[i + 1, t, it, round(s, 3)] for i, (t, it, s) in enumerate(r["hits"])]
        return r["reply"], info, rows

    with gr.Blocks(title="Fintech Support Assistant") as demo:
        gr.Markdown(
            "# Fintech Support Assistant\n"
            "Semantic search over Banking77 customer queries (MiniLM + cosine) plus a QLoRA fine-tuned "
            "Qwen2.5-1.5B. Answers describe a **fictional** fintech app's policies (synthetic demo data)."
        )
        with gr.Row():
            with gr.Column(scale=2):
                q = gr.Textbox(label="Customer question", lines=2, placeholder="e.g. my card has not arrived")
                mode = gr.Radio(modes, value=modes[0], label="Answer mode",
                                info="hybrid = LLM checked against retrieval | rag = policy in prompt | llm = fine-tuned only | retrieval = policy text only")
                thr = gr.Slider(0.0, 1.0, value=default_thr, step=0.01,
                                label="Out-of-scope threshold (minimum similarity)")
                btn = gr.Button("Ask", variant="primary")
            with gr.Column(scale=3):
                ans = gr.Textbox(label="Assistant answer", lines=5)
                info = gr.Markdown()
                table = gr.Dataframe(headers=["#", "Similar past query", "Intent", "Cosine"], interactive=False)
        gr.Examples(EXAMPLES, inputs=q)
        btn.click(respond, [q, mode, thr], [ans, info, table])
        q.submit(respond, [q, mode, thr], [ans, info, table])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="retrieval only (no GPU needed)")
    ap.add_argument("--adapter", default="outputs/qwen25_banking_lora")
    ap.add_argument("--data", default="outputs/instruction_dataset.jsonl")
    ap.add_argument("--thr", type=float, default=0.45)
    ap.add_argument("--agree", type=float, default=0.8)
    ap.add_argument("--share", action="store_true", help="create a public gradio link")
    args = ap.parse_args()

    from rag_core import SupportAssistant
    bot = SupportAssistant(adapter_dir=args.adapter, dataset_jsonl=args.data, load_llm=not args.no_llm)
    build_app(bot, default_thr=args.thr, default_agree=args.agree).launch(share=args.share)
