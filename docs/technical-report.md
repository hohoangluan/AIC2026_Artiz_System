# Technical report digest

The original report is preserved at the repository root. It predates the switch to ChunkFormer ASR, DeepSolo/PARSeq and Gemma OCR, and caption retrieval; `architecture.md` describes the current code. Its central design is a two-part system: offline indexing builds multimodal signals and online retrieval turns a user description into ranked video frames or temporal chains.

The implemented path in this snapshot is:

video -> shots and transcript -> Pipeline G keyframes -> OCR, captions and SigLIP2 -> Milvus/Elasticsearch/MongoDB -> parallel retrieval and RRF -> temporal alignment -> UI inspection and submission.

The report's representative hard query combines objects, appearance, actions and relationships. The practical lesson is encoded in the UI workflow: start with a discriminative action or detail, inspect neighboring frames, then add a small number of clarifying hints. A long paragraph can overrepresent common visual context and reduce ranking quality.

The report describes KIS, Q&A and TRAKE as submission formats. In the current backend these are submission concerns; search returns chains, and every answer still needs the original frame_idx.
