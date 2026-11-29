# rag_core.py - retrieval + fine-tuned LLM support assistant
try:
    from unsloth import FastLanguageModel   # must be imported before transformers
except Exception:
    FastLanguageModel = None

import json
import numpy as np

SYSTEM = ("You are a customer support assistant for a digital bank (fintech app). "
          "Answer briefly and accurately using the bank's policies and app steps.")
REFUSAL = ("I can only help with questions about your account, cards, transfers and payments in this app. "
           "For anything else, please use a different service or contact a qualified professional.")
FALLBACK = ("Thanks for reaching out. Please open the app and go to Help to find the steps for this, "
            "or contact our support team in the app and we will assist you.")
RAG_TEMPLATE = ("Customer question: {q}\n\n"
                "Relevant policy from our knowledge base:\n{policy}\n\n"
                "Reply to the customer in 1-3 sentences, using only this policy.")


class SupportAssistant:
    """Semantic search (MiniLM + cosine) over Banking77 queries, plus the QLoRA-tuned Qwen2.5 model.

    modes:
      retrieval - return the policy answer of the intent voted by the top-5 similar queries
      llm       - fine-tuned model alone (what Task 4 evaluated)
      rag       - retrieved policy is put in the prompt, fine-tuned model writes the reply
      hybrid    - fine-tuned model answers; if its answer does not agree with the retrieved policy
                  (cosine < agree_sim) the retrieved policy text is returned instead (verify-and-correct)
    Questions whose best similarity is below min_sim are treated as out of scope.
    """

    def __init__(self, adapter_dir="outputs/qwen25_banking_lora",
                 dataset_jsonl="outputs/instruction_dataset.jsonl",
                 load_llm=True, retr_model="all-MiniLM-L6-v2"):
        from datasets import load_dataset
        from sentence_transformers import SentenceTransformer

        # retrieval index = Banking77 TRAIN split only (test queries stay unseen for evaluation)
        ds = load_dataset("PolyAI/banking77", split="train")
        names = ds.features["label"].names
        self.texts = list(ds["text"])
        self.intents = [names[i] for i in ds["label"]]

        # one policy answer per intent (from the instruction dataset built in Task 4)
        self.policy = {}
        with open(dataset_jsonl) as f:
            for line in f:
                r = json.loads(line)
                if r["split"] == "train" and r["intent"] != "out_of_scope":
                    self.policy.setdefault(r["intent"], r["response"])

        self.embedder = SentenceTransformer(retr_model)
        self.doc_emb = self.embedder.encode(self.texts, normalize_embeddings=True,
                                            batch_size=128, show_progress_bar=True)
        self.model, self.tok = None, None
        if load_llm:
            self._load_llm(adapter_dir)

    # ---------- LLM ----------
    def _load_llm(self, adapter_dir):
        if FastLanguageModel is None:
            raise RuntimeError("unsloth is not available. Install it or use load_llm=False (retrieval mode).")
        self.model, self.tok = FastLanguageModel.from_pretrained(
            model_name=adapter_dir, max_seq_length=1024, dtype=None, load_in_4bit=True)
        FastLanguageModel.for_inference(self.model)

    def _generate(self, user_msg, max_new_tokens=120):
        import torch
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        ids = (ids["input_ids"] if hasattr(ids, "keys") else ids).to("cuda")
        with torch.no_grad():   # one question at a time: no padding (batched padded fp16 caused glitches)
            out = self.model.generate(input_ids=ids, max_new_tokens=max_new_tokens, do_sample=False,
                                      use_cache=True, pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()

    # ---------- retrieval ----------
    def retrieve(self, query, k=5):
        q = self.embedder.encode([query], normalize_embeddings=True)[0]
        sims = self.doc_emb @ q                      # cosine (vectors are unit length)
        top = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in top]

    def route(self, hits):
        votes = {}
        for i, s in hits:
            votes[self.intents[i]] = votes.get(self.intents[i], 0.0) + s
        return max(votes, key=votes.get)

    # ---------- main entry ----------
    def answer(self, query, mode="hybrid", k=5, min_sim=0.45, agree_sim=0.8):
        hits = self.retrieve(query, k)
        top_sim = hits[0][1]
        intent = self.route(hits)
        policy = self.policy.get(intent, FALLBACK)
        out_of_scope = top_sim < min_sim
        source, agree = None, None

        if mode == "retrieval" or self.model is None:
            reply, source = (REFUSAL, "refusal") if out_of_scope else (policy, "policy")
        elif mode == "llm":
            reply, source = self._generate(query), "llm"
        elif mode == "rag":
            if out_of_scope:
                reply, source = self._generate(query), "llm"      # tuned model has refusal training
            else:
                reply, source = self._generate(RAG_TEMPLATE.format(q=query, policy=policy)), "llm+context"
        else:  # hybrid
            llm = self._generate(query)
            if out_of_scope:
                reply, source = llm, "llm"                        # off-topic: keep the model's refusal
            else:
                a = self.embedder.encode([llm, policy], normalize_embeddings=True)
                agree = float(a[0] @ a[1])
                reply, source = (llm, "llm (verified)") if agree >= agree_sim else (policy, "policy (LLM disagreed)")

        return {"reply": reply, "intent": intent, "top_sim": top_sim, "policy": policy,
                "out_of_scope": out_of_scope, "source": source, "agree": agree,
                "hits": [(self.texts[i], self.intents[i], s) for i, s in hits]}
