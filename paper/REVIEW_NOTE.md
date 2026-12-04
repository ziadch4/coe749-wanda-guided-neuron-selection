# Manuscript review note

This manuscript is for Mohamad Ziad Chatila's review. Its experimental values come from the supplied CSVs, 20-run journal and raw outputs, six printed FLAP runs, and saved non-FLAP plans. No additional model-evaluation results were created.

The main paper is eight pages, followed by references and three appendix pages. The editable DOCX uses native Word equations and tables; the PDF is rendered from that DOCX. `build_paper.py` regenerates the Markdown, figures, and DOCX from repository data. The final PDF should be exported from the regenerated DOCX and visually reviewed.

The author should inspect the cited sources and verify that the implementation account matches their work before submission.

Remaining evidence limitations are disclosed in the manuscript: FLAP full-precision raw outputs and environment records are unavailable; no repeated calibration draws, independent-q ablation, progressive-calibration result, or inference-speed benchmark was supplied. Original empirical CSVs are preserved. The separate corrected standard-error table only fixes two boolean distance-to-chance flags.
