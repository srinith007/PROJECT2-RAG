# Personal Document Assistant

Ask questions about selected documents in a Streamlit chat and inspect the source passages behind each answer. Compare Dense, Sparse (BM25 Plus) and Hybrid retrieval.

[Project report](Project-Report.docx) · [45 benchmark responses](examples/benchmark/answers.csv) · [Metrics](examples/benchmark/metrics.csv) · [Manual review](examples/benchmark/review.csv)

## Try the assistant

Chat opens first. Toggle one or more filename buttons or choose **Select all** and ask a question. The selector shows the grocery list and workshop note from `examples/`, eleven fictional samples from [documents](documents/), and your local uploads. New uploads go to `private/documents/` and open in Chat. Switching the selection clears the conversation. In a combined answer, match the document number to the filename under Inspect retrieved passages.

## Start the app

Use Python 3.11 and uv. Run these commands from the project folder on a fresh checkout.

```sh
uv sync --locked
cp -n .env.example .env
```

Set `OPENROUTER_API_KEY` in `.env` for answer generation. Set `PINECONE_API_KEY` for Dense and Hybrid search. Choose Sparse in Chat settings to use the app without Pinecone. Keep keys private. API calls may incur charges.

Start the interface from the same folder.

```sh
uv run --locked streamlit run app.py
```

Open [Personal Document Assistant](http://127.0.0.1:8501). Try [the workshop note](examples/workshop.md). Ask “Which room is the workshop in?” and then “Who is the keynote speaker?” The note identifies the room and leaves the speaker unspecified.

The terminal interface accepts a local path and optional quoted questions.

```sh
uv run --locked python rag.py --show-chunks examples/workshop.md "What should I bring?"
```

## File support and privacy

- Select a text-based PDF, DOCX, TXT, Markdown or CSV file up to 20 MB in the browser. Use UTF-8 for text formats. Scanned images require OCR. Word extraction covers body paragraphs and tables. CSV is searched as text.
- Keep personal files out of `documents/`, which is published with the repository. Uploads are saved in the Git-ignored `private/documents/` folder. Remove local copies there when no longer needed. Dense and Hybrid send the extracted passages to Pinecone for storage and send questions to Pinecone. Sparse (BM25 Plus) searches locally without Pinecone. When matching passages are found, the question goes to OpenRouter for generation. OpenRouter also receives up to three matching passages per selected document. Use only files you are comfortable sharing with these services.
- Closing the tab, changing documents or clearing chat leaves indexed content in Pinecone. Manage stored namespaces in the Pinecone console. This local demo is for a single user.
- Ask self-contained questions. Chat history is displayed for reference. The model sees only the current question and its retrieved evidence. It may miss details when asked to summarize a long document or calculate across many rows.

## How it works

PyPDF, python-docx or UTF-8 decoding extracts the text. LangChain splits it into passages of up to 500 characters with up to 100 characters of overlap. PDFs retain page numbers. Other formats receive sequential passage numbers.

Pinecone embeds the passages using llama-text-embed-v2 in the personal-document-assistant index. A content hash selects a namespace so different document contents stay separate. Dense search returns up to three matches per file. For each selected document, hybrid search combines up to 20 semantic matches with BM25Plus keyword scores over the complete document using reciprocal rank fusion.

OpenRouter defaults to GPT-4.1 Mini, a paid model. To use a different model, set `OPENROUTER_MODEL` in `.env` and restart the app. The prompt in rag.py requests answers grounded in the excerpts. Missing or invalid source labels trigger a fallback. A valid citation alone cannot establish factual support. Open the retrieved passages to verify claims.

## Offline checks

Run the unit tests and a two-question retrieval check without API keys.

```sh
uv run --locked python -m unittest -v
uv run --locked python evaluate.py --mode sparse examples/workshop.md examples/workshop.csv
```

The offline tests cover file formats, search, citations and document switching. Sparse evaluation runs offline. The other modes use Pinecone. Supply any document and a CSV with question and evidence columns. Each evidence value must match text in one extracted passage. Use --mode dense, --mode sparse or --mode hybrid to compare ranks. The output CSV at the project root contains excerpts and is ignored by Git.

The [original benchmark](examples/baseline/) used a two-page sample PDF and document-specific keyword filtering. Its results describe that earlier experiment only. See the [project report](Project-Report.docx) for design decisions and results.

## Saved evaluations and optional live runs

A fresh checkout includes all ten benchmark files listed in [samples.json](examples/qa/samples.json). The travel policy, hotel receipt and Night Sky Festival guide are additional demo files. The benchmark uses only the ten named files.

### Balanced answer evaluation

[Ten sample questions](examples/qa/questions.csv) cover five supported facts and five missing facts. Run `uv run --locked python evaluate_qa.py` with the original ten local samples. This checks the file hashes before sending anything, uses local Sparse search and calls the configured OpenRouter model for matching passages. Model charges may apply. No Pinecone index is needed.

[Results](examples/qa/reviewed-run.csv) record the answer, number of retrieved passages, citation check, elapsed time and outcome. A positive case needs the expected numeric value and a citation to supporting evidence from each requested file. Negative cases require the app’s exact fallback. An API error counts separately. The fallback can also result from rejected citations. These checks measure visible app behavior, not the truth of every generated claim.

### Fifteen-question comparison across three modes

The answer evaluation in the [report](Project-Report.docx) compares 45 runs. [Questions, answers and latency](examples/benchmark/answers.csv) · [Retrieval metrics](examples/benchmark/metrics.csv) · [Manual review](examples/benchmark/review.csv).

Run `uv run --locked python evaluate_modes.py` for a new comparison using the ten original fixtures. It verifies file hashes, prepares the sample Pinecone namespaces and uses the configured OpenRouter model. Charges may apply. It resumes partial runs under examples/benchmark/latest. Give --output a fresh directory for a new trial. Use `uv run --locked python evaluate_modes.py --summarize-only --output examples/benchmark` to regenerate the saved metrics offline. The manual review applies only to the saved 45 responses.

Chunk IDs are local to the listed files in order. Each answerable case has one labeled chunk per required file. Complete evidence requires every target in the top three of its file. For each question, precision_at_3 uses three slots per file, even if fewer passages exist. returned_precision divides by actual hits instead. recall_at_3 counts the fraction of target chunks found. Results average over the ten answerable questions. No-answer cases are judged on restraint separately. Retrieval timing starts after parsing and indexing. Total time includes retrieval, generation and validation. The small fixtures and single run per mode limit generalization.
