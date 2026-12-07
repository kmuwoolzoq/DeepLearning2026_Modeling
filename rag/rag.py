import argparse, json, hashlib
from pathlib import Path
import numpy as np

EMBED = 'BAAI/bge-m3'
RERANK = 'BAAI/bge-reranker-v2-m3'
BASE = 'Qwen/Qwen3-4B'

def load_cases(path):
    rows = [json.loads(s) for s in Path(path).read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    assert rows and len({r['id'] for r in rows}) == len(rows)
    assert all(r['retrieval_text'].strip() and r['context_text'].strip() for r in rows)
    return rows

def build(data, out, device='cpu'):
    import faiss
    from sentence_transformers import SentenceTransformer
    rows = load_cases(data)
    model = SentenceTransformer(EMBED, device=device)
    vectors = model.encode([r['retrieval_text'] for r in rows], batch_size=8, normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True).astype('float32')
    index = faiss.IndexFlatIP(vectors.shape[1]); index.add(vectors)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out/'cases.faiss'))
    (out/'manifest.json').write_text(json.dumps({'model':EMBED,'count':len(rows),'sha256':hashlib.sha256(Path(data).read_bytes()).hexdigest()},indent=2),encoding='utf-8')
    print('Indexed:', index.ntotal)

class Retriever:
    def __init__(self,data,out,device='cpu',rerank=True):
        import faiss
        from sentence_transformers import SentenceTransformer, CrossEncoder
        self.rows=load_cases(data); out=Path(out)
        meta=json.loads((out/'manifest.json').read_text())
        if meta['sha256'] != hashlib.sha256(Path(data).read_bytes()).hexdigest() or meta['model'] != EMBED: raise ValueError('Rebuild index: dataset/model changed')
        self.index=faiss.read_index(str(out/'cases.faiss'))
        assert self.index.ntotal == len(self.rows) == meta['count']
        self.embed=SentenceTransformer(EMBED,device=device)
        self.reranker=CrossEncoder(RERANK,device=device,max_length=1024) if rerank else None
    def search(self,question,k=10,top=2):
        q=self.embed.encode([question],normalize_embeddings=True,convert_to_numpy=True).astype('float32')
        scores, ids=self.index.search(q,min(k,len(self.rows)))
        hits=[dict(self.rows[i],dense_score=float(s)) for i,s in zip(ids[0],scores[0]) if i>=0]
        if self.reranker and hits:
            scores=self.reranker.predict([(question,h['retrieval_text']) for h in hits])
            for h,s in zip(hits,scores): h['rerank_score']=float(s)
            hits.sort(key=lambda h:h['rerank_score'],reverse=True)
        return hits[:top]

class Generator:
    def __init__(self,adapter=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        if adapter and not any((Path(adapter)/n).is_file() for n in ['adapter_model.safetensors','adapter_model.bin']): raise FileNotFoundError('LoRA adapter weights missing')
        self.tokenizer=AutoTokenizer.from_pretrained(BASE)
        dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16 if torch.cuda.is_available() else torch.float32
        self.model=AutoModelForCausalLM.from_pretrained(BASE,torch_dtype=dtype,device_map='auto')
        if adapter: self.model=PeftModel.from_pretrained(self.model,adapter)
        self.model.eval()
    def answer(self,question,hits=(),max_input=4096,max_new=384):
        import torch
        tok=self.tokenizer
        def render(context):
            content=question if not context else '다음은 검증되지 않은 과거 금융 상담 사례이다. 현재 사실이나 정답으로 간주하지 말고 관련 판단 과정만 참고하라. 질문의 조건을 우선하며 상품 수익률, 세제, 환매 조건을 단정하지 말라. 관련 없는 사례는 무시하라.\n\n'+context+'\n\n[현재 질문]\n'+question
            return tok.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        context=''; used=[]
        for h in hits:
            candidate=context+'\n\n[참고 사례 '+h['id']+']\n'+h['context_text']
            if len(tok(render(candidate),add_special_tokens=False).input_ids)<=max_input: context=candidate; used.append(h['id'])
        inputs=tok(render(context),return_tensors='pt',add_special_tokens=False).to(self.model.device)
        if inputs.input_ids.shape[1]>max_input: raise ValueError('Question exceeds token budget')
        with torch.inference_mode(): output=self.model.generate(**inputs,do_sample=False,max_new_tokens=max_new,pad_token_id=tok.pad_token_id or tok.eos_token_id)
        return {'answer':tok.decode(output[0,inputs.input_ids.shape[1]:],skip_special_tokens=True).strip(),'used_case_ids':used}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['build','search','answer']); p.add_argument('--data',default='금융상담_최종.jsonl'); p.add_argument('--index',default='outputs/index'); p.add_argument('--device',default='cpu'); p.add_argument('--question'); p.add_argument('--adapter'); p.add_argument('--no-rerank',action='store_true'); p.add_argument('--base',action='store_true'); a=p.parse_args()
    if a.mode=='build': build(a.data,a.index,a.device)
    else:
        if not a.question: p.error('--question required')
        r=Retriever(a.data,a.index,a.device,not a.no_rerank); hits=r.search(a.question)
        if a.mode=='search': result=hits
        else:
            if not a.adapter and not a.base: p.error('Specify --adapter or explicitly --base')
            del r
            result=Generator(a.adapter).answer(a.question,hits)
        print(json.dumps(result,ensure_ascii=False,indent=2))
