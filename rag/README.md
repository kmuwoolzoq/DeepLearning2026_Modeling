# Financial Case-based RAG
기존 9,001개 사례의 retrieval_text를 BGE-M3로 임베딩하고 FAISS cosine 검색 후 BGE reranker로 상위 2개 사례를 선택한다. context_text는 원본 그대로 유지하며 전체 사례가 토큰 예산에 들어가는 경우에만 제공한다. 기존 Qwen3-4B LoRA 가중치는 변경하지 않는다.

## 실행
GPU 환경에 맞는 PyTorch를 먼저 설치한다. 기존 금융상담_최종.jsonl을 이 폴더에 복사한다. 모델 다운로드에는 인터넷이 필요하다.

```bash
pip install -r requirements.txt
python rag.py build --device cuda
python rag.py search --question "장기 투자에서 위험과 유동성을 어떻게 고려해야 하나요?" --device cuda
python rag.py answer --question "장기 투자에서 위험과 유동성을 어떻게 고려해야 하나요?" --adapter "../outputs/final/qwen3_4b_lora/final_adapter"
```
검색은 CPU에서도 가능하다. 생성은 GPU 권장. Adapter 경로는 실제 가중치가 있는 위치로 수정한다. Base 모델만 테스트하려면 --adapter 대신 --base를 명시한다. --no-rerank로 dense 검색만 비교 가능하다.

## 제한
원본 split 정보가 없으므로 전체 데이터 인덱스는 외부 독립 평가용 후보이다. 평가 문항 및 유사 사례 중복 검사를 먼저 진행하고, 이 데이터 자체로 평가할 경우 원본 split 복원 후 인덱스를 재구축해야 한다. 모든 사례는 미검증이며 상품 사실의 공식 근거로 사용하지 않는다. 검색 점수는 정답 확률이 아니다. 현재 환경에서 모델 다운로드 및 실제 임베딩/생성은 실행하지 않았다.
