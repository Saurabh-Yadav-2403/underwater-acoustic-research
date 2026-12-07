# ICACCP 2027 submission roadmap

**Status date:** 6 December 2026  
**Target deadline:** 20 December 2026

## Current state

The main experiment set is complete. The work includes all 609 available DeepShip recordings, recording-grouped five-fold evaluation, classical baselines, a compact log-mel CNN, DANN transfer to five vessel-disjoint UniqueShip folds, and a clean-trained synthetic-noise sensitivity analysis.

The strongest internal DeepShip result is scaled logistic regression at 75.53% pooled recording accuracy and 74.47% macro-F1. On the external UniqueShip clips, the scaled RBF-SVM is strongest at 45.22% accuracy and 43.37% macro-F1. DANN reaches 44.43% and 42.43%; its gains over a matched CNN control vary by fold and do not beat the SVM. The paper should present this as a comparative cross-dataset evaluation, not a new superior classifier or a robustness method.

The candidate paper has been revised into plain academic prose, the repeated objective list was removed, its numerical citations were reconciled with the reference list, and one workflow figure was added. It still requires final author review and venue-specific formatting checks; it is not yet a submission-ready file. No plagiarism-similarity or AI-detection scan was run, so this revision cannot be certified as plagiarism-free or assigned a detector score.

## Recommended track and format

Submit to **Track 3: Computer Vision, Image & Signal Processing**. Its listed topics explicitly include speech, audio and acoustic signal processing, plus signal classification. Track 1 is a secondary fit because the study also evaluates transfer learning.

The current call encourages 10–12 pages using its Springer conference template. It says accepted, registered and presented papers will be considered for publication by Springer; this wording is not a guarantee of Springer publication. The 2027 call's template link leads to general Springer guidance rather than a clearly identified proceedings-series template. ICACCP 2025 proceedings appeared in Lecture Notes in Networks and Systems, but the 2027 series is not named in the call. Ask the organizers which exact template and proceedings series apply before final layout.

Sources: [ICACCP 2027 call for papers](https://www.icaccpa.in/call-for-papers.html), [ICACCP 2027 important dates](https://icaccpa.in/index.html), [Springer page for ICACCP 2025, Volume 2](https://link.springer.com/book/10.1007/978-3-032-13544-5).

## Remaining work, in order

1. **Confirm the final submission format with ICACCP.** Ask which Springer proceedings series and Word/LaTeX template govern 2027 submissions, whether the 10–12 page target includes references, and whether the 2027 publication arrangement is confirmed. The conference flyer says Springer collaboration is “Applied for,” so verify publication status before paying or making a firm publication promise.
2. **Keep dataset provenance auditable.** The author accepts responsibility for the Kaggle copy’s authorized use and attribution. The Kaggle dataset page itself reports its license as Unknown. Retain the license/authorization evidence and original dataset attribution with research records; do not describe the Kaggle page as displaying a specific open license.
3. **Conduct an author-led technical and citation check.** Verify each bibliography entry against its publisher or repository record, confirm all in-text citations point to the right work, and review the claims, split protocol, class names, training details and reported values against the saved experiment outputs. Add author email/ORCID and any requested disclosures. Springer guidance says AI assistance in manuscript content must receive human verification and may require disclosure under its policy.
4. **Apply the confirmed proceedings template.** Keep the contribution narrow: controlled DeepShip-to-UniqueShip comparison; DANN is exploratory; noise is a clean-trained sensitivity analysis. Do not claim unseen-vessel DeepShip generalization, noise robustness, edge readiness, or neural-model superiority.
5. **Render and inspect the final file.** Check every page, tables, equations, references, the 10–12 page target and any template requirements. This workspace does not currently have the required bundled LibreOffice renderer, so this visual quality check remains undone.
6. **Submit in the conference portal by 20 December 2026.** Confirm all coauthor/author details, originality requirements, declarations and file format before uploading. If accepted, follow registration and presentation requirements; the call links Springer consideration to accepted, registered and presented papers.

## Publication-readiness decision

**Experiments:** complete.  
**Research claims:** narrowed to match the evidence.  
**Manuscript:** candidate draft prepared.  
**Ready to submit today:** no; official template confirmation, author/citation review, and rendered page inspection remain.

The conference is scheduled for 8–10 April 2027. The conference website lists the full-paper deadline as 20 December 2026, acceptance notification as 8 February 2027, early-bird registration as 11 February, and author registration as 22 February.
