"""Write chatbot/dataset/metadata.csv: one row per PDF with lender, type, applies-to, status and source.

status: current | withdrawn (RBI watermark; superseded) | unverified (third-party/blog-style or not checked against official source)
Run after the PDFs are in place; fails loudly if a PDF has no entry so new files are never left untagged.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scrape_to_pdf import SOURCES  # noqa: E402

DATASET = Path(__file__).resolve().parents[1] / "dataset"
PDF_ROOT = DATASET / "pdfs"
COLLECTED = "2026-11-18"

# file name -> (lender, lender_type, doc_type, applies_to, status, source_url)
MANUAL = {
    "RBI_Digital_Lending_Directions_2025.pdf": ("RBI", "regulator", "regulation", "banks+nbfcs", "withdrawn", "https://www.rbi.org.in/scripts/FS_Notification.aspx?Id=12848"),
    "RBI_NBFC_Responsible_Business_Conduct_Directions.pdf": ("RBI", "regulator", "regulation", "nbfcs", "current", "https://www.rbi.org.in/scripts/NotificationUser.aspx?Id=12942"),
    "RBI_NBFC_Responsible_Business_Conduct_Annex1_KFS_Format.pdf": ("RBI", "regulator", "regulation", "nbfcs", "current", "https://rbidocs.rbi.org.in/rdocs/content/pdfs/362MD29092026_AN1.pdf"),
    "RBI_Prepayment_Charges_on_Loans_Directions_2025.pdf": ("RBI", "regulator", "regulation", "banks+nbfcs", "withdrawn", "https://www.rbi.org.in/scripts/FS_Notification.aspx?Id=12878"),
    "SBI_Personal_Loan_Key_Fact_Statement.pdf": ("SBI", "bank", "kfs", "", "current", "https://sbi.bank.in/documents/53471/58026272/Key+Fact+Statement+for+Personal+Loan-English.pdf/6b2f0a4b-da40-6c40-3ade-d5fa9e58922c"),
    "SBI_Personal_Loan_MITC.pdf": ("SBI", "bank", "mitc", "", "current", "https://www.sbi.co.in/documents/16012/77757/Personal+Loans+-+MITC.pdf"),
    "Axis_Personal_Loan_Terms_and_Conditions.pdf": ("Axis Bank", "bank", "terms", "", "current", "https://www.axisbank.com/docs/default-source/default-document-library/personal-loans-tc.pdf"),
    "Axis_Personal_Loan_Agreement.pdf": ("Axis Bank", "bank", "agreement", "", "current", "https://Www.Axisbank.Com/docs/default-source/default-document-library/pl_agreement.pdf"),
    "Kotak_Personal_Loan_MITC_alt.pdf": ("Kotak Mahindra Bank", "bank", "mitc", "", "unverified", "https://kotak.com/content/dam/Kotak/gsfcfiles/loan/pl-mitc.pdf"),
    "Kotak_Key_Fact_Statement_Template.pdf": ("Kotak Mahindra Bank", "bank", "kfs", "", "unverified", "https://www.kotak.bank.in/content/dam/Kotak/files/key-fact-statement/KFS-White.pdf"),
    "ICICI_Fair_Practices_Code_Apr2023.pdf": ("ICICI Bank", "bank", "policy", "", "unverified", "https://www.shanghaibranch.icicibank.com/content/dam/icicibank/india/managed-assets/revamp-page-images/docs/pdf/fair-practices-code-april-2023.pdf"),
}

LENDERS = {  # folder -> (lender, lender_type)
    "hdfc": ("HDFC Bank", "bank"), "icici": ("ICICI Bank", "bank"), "sbi": ("SBI", "bank"), "axis": ("Axis Bank", "bank"),
    "kotak": ("Kotak Mahindra Bank", "bank"), "bank_of_baroda": ("Bank of Baroda", "bank"),
    "idfc_first": ("IDFC FIRST Bank", "bank"), "bajaj_finance": ("Bajaj Finance", "nbfc"), "tata_capital": ("Tata Capital", "nbfc"),
}
OFFICIAL_PAGES = {"HDFC_Personal_Loan_Interest_Rates_and_Charges.pdf", "ICICI_Personal_Loan_Service_Charges.pdf", "Kotak_Personal_Loan_Fees_and_Charges.pdf"}
BLOG_HINTS = ("Guide", "Explained", "Avoid", "Types", "Before_Signing", "Overview")


def doc_type(name: str) -> str:
    if any(h in name for h in BLOG_HINTS):
        return "guide"
    return "fee_page"


def main() -> None:
    scraped = {name: url for _, name, _, url in SOURCES}
    rows, missing = [], []
    for pdf in sorted(PDF_ROOT.rglob("*.pdf")):
        folder = pdf.parent.name
        collected = COLLECTED
        if pdf.name in MANUAL:
            lender, ltype, dtype, applies, status, url = MANUAL[pdf.name]
        elif pdf.name in scraped and folder in LENDERS:
            lender, ltype = LENDERS[folder]
            dtype = doc_type(pdf.name)
            applies = ""
            status = "current" if pdf.name in OFFICIAL_PAGES else "unverified"
            url = scraped[pdf.name]
            sidecar = DATASET / "scraped_pages" / pdf.relative_to(PDF_ROOT).with_suffix(".json")
            if sidecar.exists():  # re-scraped pages carry their own scrape date
                collected = json.loads(sidecar.read_text(encoding="utf-8"))["scraped_on"]
        else:
            missing.append(pdf.name)
            continue
        if ltype in ("bank", "nbfc") and not applies:
            applies = "lender-specific"  # only describes that lender's own product; applies_to matters for RBI rules
        rows.append({
            "file": str(pdf.relative_to(PDF_ROOT)).replace("\\", "/"), "lender": lender, "lender_type": ltype,
            "doc_type": dtype, "applies_to": applies, "status": status, "source_url": url, "collected_date": collected,
        })
    if missing:
        raise SystemExit(f"No metadata entry for: {missing}")
    out = DATASET / "metadata.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
