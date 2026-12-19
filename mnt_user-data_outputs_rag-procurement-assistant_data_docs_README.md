# Knowledge base: what to put here

The sub-folder an ingested file lives in becomes its `doc_type`. Keep this layout.

```
data/docs/
  manuals/     the procurement manual            (doc_type = manuals)
  handbooks/   GeM seller documents              (doc_type = handbooks)
  tenders/     2-3 real tender documents         (doc_type = tenders)
```

## Suggested documents (download them yourself, then rename as shown)

| Folder | Document | Where to get it | Save as |
|---|---|---|---|
| manuals | **Manual for Procurement of Goods, Second Edition, 2024** (Dept. of Expenditure, Ministry of Finance) | https://doe.gov.in/manuals | `manuals/manual_for_procurement_of_goods_2024.pdf` |
| handbooks | **GeM Handbook** (July 2018) | https://www.svc.ac.in/SVC_MAIN/Policy/GeM_handbook.pdf (a copy; look for a newer one on gem.gov.in) | `handbooks/gem_handbook_2018.pdf` |
| handbooks | **Pre-Requisites for GeM Seller Registration** (v1.2) | https://assets-bg.gem.gov.in/resources/pdf/seller-registration-pre-requisites-v1.2.pdf | `handbooks/gem_seller_registration_prerequisites.pdf` |
| handbooks (optional) | other seller documents on the GeM seller support page (EMD creation process, ePBG format, seller rating) | https://assets-bg.gem.gov.in/support/sellers | `handbooks/gem_<topic>.pdf` |
| tenders | **2-3 real tender documents** for goods: the full bid document (NIT + eligibility + conditions), not just the notice | Central Public Procurement Portal https://eprocure.gov.in, or GeM bids https://bidplus.gem.gov.in | `tenders/tender_1_<short-name>.pdf`, `tenders/tender_2_<short-name>.pdf`, ... |

## Naming rules (the test set relies on them)

* Tender files must start with `tender_1_`, `tender_2_`, `tender_3_`. Questions Q08-Q11 in
  `evaluation_questions.json` use these prefixes to know which tender they are about.
* Do not use the words `manual` or `gem` inside tender file names.
* Use PDFs with a text layer (you can select the text). Scanned image PDFs produce no text.
* Choose tenders with different content (for example one with an EMD and one with a bid
  securing declaration) so that questions are not answered identically by every tender.

## Notes for your report

* The 2024 Manual is amended by later Department of Expenditure office memoranda (for example
  OM F.2/2/2026-PPD on abnormally low bids, para 7.6.7). The agent answers from the document
  text you load, not from later amendments. State this in your limitations.
* Say in the report why you chose each document (the assignment asks for a short note).
