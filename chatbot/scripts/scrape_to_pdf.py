"""Scrape public web pages and save each as a named PDF in chatbot/dataset/pdfs/<section>/.

Usage: python scrape_to_pdf.py            (scrapes every entry in SOURCES)
Each PDF starts with the source URL and the date scraped, so the RAG pipeline can cite and date it.
"""
import datetime
import json
import re
import sys
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from fpdf import FPDF

ROOT = Path(__file__).resolve().parents[1] / "dataset" / "pdfs"
SIDECAR_ROOT = Path(__file__).resolve().parents[1] / "dataset" / "scraped_pages"  # <name>.json with real page sections
FONT = Path(r"C:\Windows\Fonts\arial.ttf")
FONT_BOLD = Path(r"C:\Windows\Fonts\arialbd.ttf")
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; LoanFileAI-DataCollector/0.1)"}

# (section folder, output file name, title, url)
SOURCES = [
    ("bank_documents/hdfc", "HDFC_Personal_Loan_Interest_Rates_and_Charges.pdf", "HDFC Bank - Personal Loan Interest Rates and Charges", "https://www.hdfc.bank.in/personal-loan/interest-rates-and-charges"),
    ("bank_documents/hdfc", "HDFC_Personal_Loan_Overview.pdf", "HDFC Bank - Personal Loan Overview", "https://www.hdfc.bank.in/personal-loan"),
    ("bank_documents/hdfc", "HDFC_Personal_Loan_Processing_Fees_Guide.pdf", "HDFC Bank - Processing Fees and Charges for Personal Loan", "https://www.hdfc.bank.in/blogs/personal-loan/what-are-the-charges-you-incur-on-a-personal-loan"),
    ("bank_documents/icici", "ICICI_Personal_Loan_Service_Charges.pdf", "ICICI Bank - Personal Loan Service Charges and Fees", "https://www.icici.bank.in/personal-banking/loans/personal-loan/service-charges"),
    ("bank_documents/icici", "ICICI_Personal_Loan_Interest_Rates.pdf", "ICICI Bank - Personal Loan Interest Rates", "https://www.icicibank.com/personal-banking/loans/personal-loan/personal-loan-interest-rates"),
    ("bank_documents/sbi", "SBI_Xpress_Elite_Personal_Loan.pdf", "SBI - Xpress Elite Personal Loan", "https://sbi.co.in/web/personal-banking/loans/personal-loans/sbi-xpress-elite"),
    ("bank_documents/axis", "Axis_Personal_Loan_Overview.pdf", "Axis Bank - Personal Loan Overview", "https://www.axis.bank.in/retail/loans/personal-loan"),
    ("bank_documents/kotak", "Kotak_Personal_Loan_Fees_and_Charges.pdf", "Kotak Mahindra Bank - Personal Loan Fees and Charges", "https://www.kotak.bank.in/en/personal-banking/loans/personal-loan/fees-and-charges.html"),
    ("bank_documents/kotak", "Kotak_Common_Personal_Loan_Fees_Explained.pdf", "Kotak Mahindra Bank - Common Fees and Charges on Personal Loans", "https://www.kotak.bank.in/en/stories-in-focus/loans/personal-loan/understanding-the-common-fees-and-charges-related-to-personal-loan.html"),
    ("nbfc_documents/bajaj_finance", "Bajaj_Finserv_Personal_Loan_Fees_and_Charges.pdf", "Bajaj Finance - Fees and Charges", "https://www.bajajfinserv.in/all-fees-and-charges"),
    ("nbfc_documents/bajaj_finance", "Bajaj_Finserv_Personal_Loan_Charges_Guide.pdf", "Bajaj Finance - Charges Applicable on Personal Loan", "https://www.bajajfinserv.in/insights/everything-you-should-know-about-the-fees-and-charges-applicable-on-your-personal-loan"),
    ("nbfc_documents/bajaj_finance", "Bajaj_Finserv_Before_Signing_Loan_Agreement.pdf", "Bajaj Finance - Things to Know Before Signing a Personal Loan Agreement", "https://www.bajajfinserv.in/things-to-know-before-signing-personal-loan-agreement"),
    ("bank_documents/bank_of_baroda", "BoB_Personal_Loan_Processing_Fees_and_Charges.pdf", "Bank of Baroda - Personal Loan Processing Fees and Charges", "https://bankofbaroda.in/banking-mantra/loans-borrowings/articles/personal-loan-processing-fees-and-charges"),
    ("bank_documents/bank_of_baroda", "BoB_Complete_Guide_to_Personal_Loan.pdf", "Bank of Baroda - Complete Guide to Personal Loan", "https://www.bankofbaroda.in/banking-mantra/loans-borrowings/articles/complete-guide-to-personal-loan"),
    ("bank_documents/idfc_first", "IDFC_First_Personal_Loan_Charges_Types.pdf", "IDFC FIRST Bank - Types of Personal Loan Charges", "https://www.idfcfirstbank.com/finfirst-blogs/personal-loan/types-of-personal-loan-charges"),
    ("bank_documents/idfc_first", "IDFC_First_Avoid_Hidden_Charges_Personal_Loan.pdf", "IDFC FIRST Bank - How to Avoid Hidden Charges on a Personal Loan", "https://www.idfcfirstbank.com/finfirst-blogs/personal-loan/how-to-avoid-hidden-charges-on-a-personal-loan"),
    ("nbfc_documents/tata_capital", "Tata_Capital_Personal_Loan_Fees_and_Charges.pdf", "Tata Capital - Personal Loan Fees and Charges Explained", "https://www.tatacapital.com/blog/personal-use-loan/personal-loan-fees-and-charges-explained/"),
]


def extract_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "svg", "form", "iframe"]):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    lines = []
    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "tr", "td", "th"]):
        if el.name in ("td", "th") and el.find_parent("tr"):
            continue
        if el.name == "tr":
            text = " | ".join(c.get_text(" ", strip=True) for c in el.find_all(["td", "th"]))
        else:
            text = el.get_text(" ", strip=True)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) < 3:
            continue
        prefix = "\n## " if el.name in ("h1", "h2", "h3", "h4") else ("- " if el.name == "li" else "")
        lines.append(prefix + text)
    lines = [  # Arial lacks Devanagari/emoji glyphs; keep Latin text, rupee sign and common punctuation
        re.sub(r"[^\x20-\x7E -ÿ‐-•₹\n]", "", l.replace("‑", "-")) for l in lines
    ]
    seen, out = set(), []
    for line in lines:  # drop exact duplicates from nested tags
        if line not in seen:
            seen.add(line)
            out.append(line)
    return "\n".join(out)


def write_pdf(path: Path, title: str, url: str, body: str) -> None:
    pdf = FPDF()
    pdf.add_font("Arial", "", str(FONT))
    pdf.add_font("Arial", "B", str(FONT_BOLD))
    pdf.set_auto_page_break(True, 15)
    pdf.add_page()
    pdf.set_font("Arial", "B", 15)
    pdf.multi_cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Arial", "", 9)
    pdf.multi_cell(0, 5, f"Source: {url}\nScraped on: {datetime.date.today().isoformat()}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    for line in body.split("\n"):
        if line.startswith("\n## ") or line.startswith("## "):
            pdf.set_font("Arial", "B", 12)
            pdf.ln(2)
            pdf.multi_cell(0, 6, line.replace("## ", "").strip(), new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.set_font("Arial", "", 10)
            pdf.multi_cell(0, 5, line, new_x="LMARGIN", new_y="NEXT")
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(path))


def decode_html(r: requests.Response) -> str:
    """requests guesses ISO-8859-1 when a page sends no charset, turning curly quotes into 'â'. Try UTF-8 first."""
    try:
        return r.content.decode("utf-8")
    except UnicodeDecodeError:
        return r.content.decode(r.apparent_encoding or "latin-1", errors="replace")


def write_sidecar(section: str, name: str, title: str, url: str, body: str) -> None:
    """Save the page's real headings + text as JSON; the PDF alone cannot tell headings from body lines."""
    sections, cur = [], {"heading": title, "lines": []}
    for line in body.split("\n"):
        if line.startswith("## "):
            sections.append(cur)
            cur = {"heading": line[3:].strip(), "lines": []}
        elif line.strip():
            cur["lines"].append(line.strip())
    sections.append(cur)
    out = SIDECAR_ROOT / section / Path(name).with_suffix(".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"title": title, "url": url, "scraped_on": datetime.date.today().isoformat(),
            "sections": [{"heading": s["heading"], "text": "\n".join(s["lines"])} for s in sections if s["lines"]]}
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    for section, name, title, url in SOURCES:
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            r.raise_for_status()
            body = extract_text(decode_html(r))
            if len(body) < 500:
                print(f"SKIP  {name}: only {len(body)} chars (likely JS-rendered or blocked)")
                continue
            write_pdf(ROOT / section / name, title, url, body)
            write_sidecar(section, name, title, url, body)
            print(f"OK    {section}/{name} ({len(body)} chars)")
        except Exception as e:  # keep going; report at the end
            print(f"FAIL  {name}: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
