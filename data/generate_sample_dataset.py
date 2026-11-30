"""Generate a deterministic, clearly-synthetic labelled email dataset.

This script produces ``sample_emails.csv`` used to train and evaluate the
email threat classifier. The data is **synthetic** - it is generated from
templates, not collected from real mailboxes. It exists so the project is
reproducible without shipping anyone's private email and without depending on
an external download during CI. Any accuracy figures computed on this data
describe behaviour on this synthetic corpus only; they are not a claim about
real-world performance.

Run:
    python -m data.generate_sample_dataset
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

# Categories mirror the project brief: legitimate, phishing, BEC, spam, scam,
# and malicious (malware / malicious links).
CATEGORIES = ["legitimate", "phishing", "bec", "spam", "scam", "malicious"]

LEGIT_SENDERS = [
    ("notifications@github.com", "GitHub"),
    ("jane.doe@acme-corp.com", "Jane Doe"),
    ("hr@acme-corp.com", "Acme HR"),
    ("newsletter@industryweekly.com", "Industry Weekly"),
    ("support@atlassian.com", "Atlassian Support"),
    ("team@acme-corp.com", "Project Team"),
]
PHISH_SENDERS = [
    ("security@micr0soft-account.com", "Microsoft Account Team"),
    ("no-reply@paypa1-secure.com", "PayPal Security"),
    ("it-helpdesk@acme-corp-verify.com", "IT Helpdesk"),
    ("account@app1eid-login.com", "Apple ID"),
    ("alerts@bank-of-secure-login.com", "Online Banking"),
]
BEC_SENDERS = [
    ("ceo.robert@acme-corp-exec.com", "Robert King (CEO)"),
    ("cfo@acme-corp.co", "Finance Director"),
    ("robert.king@gmail.com", "Robert King"),
    ("procurement@acme-vendor-billing.com", "Accounts Payable"),
]
SPAM_SENDERS = [
    ("deals@shopnow-megastore.com", "Mega Deals"),
    ("promo@healthsupplements.biz", "Health Promo"),
    ("offers@casino-royale-win.net", "Casino Royale"),
    ("news@marketing-blast.info", "Marketing Blast"),
]
SCAM_SENDERS = [
    ("barrister@westlaw-trust.org", "Barrister A. Mensah"),
    ("claims@international-lottery-award.com", "Lottery Board"),
    ("dr.williams@un-relief-fund.org", "Dr. Williams"),
    ("inheritance@legacy-settlements.com", "Estate Office"),
]
MAL_SENDERS = [
    ("billing@invoices-secure-doc.com", "Billing Dept"),
    ("scanner@office-docs-share.com", "Document Scanner"),
    ("delivery@parcel-tracking-note.com", "Courier Service"),
    ("payroll@hr-statements.com", "Payroll"),
]

LEGIT_SUBJECTS = [
    "Re: Q3 planning meeting notes",
    "Your pull request was merged",
    "Weekly team status update",
    "Lunch and learn this Thursday",
    "Updated holiday schedule for the team",
    "Invoice #4821 attached for your records",
    "Welcome to the Industry Weekly newsletter",
    "Reminder: performance reviews due Friday",
]
LEGIT_BODIES = [
    "Hi team, attaching the notes from our planning session. Let me know if I missed anything. Thanks, Jane",
    "Your pull request #214 has been merged into main by a reviewer. No action is required.",
    "Here is this week's status. Two tasks completed, one carried over to next sprint. Full details on the board.",
    "We are hosting a lunch and learn on observability this Thursday at noon in room 3. All welcome.",
    "Please find the updated holiday schedule attached. Reach out to HR with any questions.",
    "Thanks for your business. The invoice for last month is attached as a PDF. Payment terms are net 30.",
    "Thanks for subscribing. This week we cover supply chain trends and three articles from our editors.",
    "A friendly reminder that performance self reviews are due at the end of the week in the HR portal.",
]

PHISH_SUBJECTS = [
    "Urgent: your account will be suspended",
    "Unusual sign-in activity detected",
    "Action required: verify your password now",
    "Your mailbox is almost full - confirm to continue",
    "Security alert: confirm your identity",
]
PHISH_BODIES = [
    "We detected unusual activity on your account. Verify your identity within 24 hours or your account will be permanently suspended. Click here to confirm: {url}",
    "Your password expires today. To avoid losing access, re-enter your credentials immediately at {url}",
    "Dear user, your mailbox storage is full. Validate your login details here to keep receiving email: {url}",
    "A new sign-in from an unrecognised device was blocked. If this was not you, secure your account now: {url}",
    "Our system requires you to reconfirm your banking login. Failure to do so will lock your account. Proceed: {url}",
]

BEC_SUBJECTS = [
    "Quick task - are you available?",
    "Urgent wire transfer needed today",
    "Change of bank details for upcoming payment",
    "Confidential - need your help",
    "Payment instruction - process before 3pm",
]
BEC_BODIES = [
    "Hi, I'm in a meeting and can't talk. I need you to process an urgent wire transfer to a new supplier. Keep this confidential and reply when ready. Sent from my iPhone.",
    "Please update the vendor bank account on file to the new details below before the next payment run. This is time sensitive and should not be delayed.",
    "Are you at your desk? I need a quick favour - purchase four gift cards for a client and send me the codes. I'll reimburse you later. Keep this between us.",
    "The attached invoice must be paid today to avoid a late penalty. Use the new account number in the invoice, our old one is closed.",
    "I need this handled discreetly. Transfer the funds to the account I'll send shortly and confirm once done. Do not loop in anyone else yet.",
]

SPAM_SUBJECTS = [
    "You won't believe these deals - 80% OFF everything",
    "Lose 10kg in two weeks guaranteed",
    "Exclusive offer just for you!!!",
    "Act now: limited time clearance sale",
    "Double your followers today",
]
SPAM_BODIES = [
    "MASSIVE clearance sale this weekend only! Everything must go. Shop now and save up to 80%. Unsubscribe anytime: {url}",
    "Scientists hate this one trick! Our new supplement melts fat fast with no diet or exercise. Order today: {url}",
    "Hot singles and casino bonuses waiting for you. Claim your free spins and bonus credits now at {url}",
    "Grow your social media followers overnight. Thousands of new fans guaranteed. Get started: {url}",
    "Final notice: your exclusive discount code expires at midnight. Redeem it here before it's gone: {url}",
]

SCAM_SUBJECTS = [
    "Congratulations! You have won the international lottery",
    "Urgent business proposal - 100% confidential",
    "Transfer of unclaimed inheritance funds",
    "You are the beneficiary of a large estate",
    "Compensation fund release - immediate response needed",
]
SCAM_BODIES = [
    "Your email was selected in our annual draw and you have won USD 2,500,000. To claim, send your full name, address and a processing fee of $250 via wire.",
    "I am a barrister handling the estate of a deceased client who shares your surname. You may inherit $8.5 million. Reply with your bank details to proceed.",
    "This is a confidential proposal. A dormant account holds unclaimed funds of $15M. Partner with me and we split 40/60 after a small upfront transfer fee.",
    "The UN relief fund has approved compensation of $500,000 in your favour. Contact our agent and pay the clearance charge to receive your funds.",
    "You are the next of kin to an unclaimed inheritance. Act now and provide identification plus an administrative fee to release the legacy.",
]

MAL_SUBJECTS = [
    "Invoice overdue - see attached statement",
    "Scanned document from the office printer",
    "Your parcel could not be delivered",
    "Payroll statement - open to review",
    "Remittance advice attached",
]
MAL_BODIES = [
    "Please review the overdue invoice attached. Open the document and enable macros to see the full statement. File: {att}",
    "A document was scanned and sent to you from the office copier. Open the attached file to view it: {att}",
    "We attempted delivery but failed. Download and open the shipping label to reschedule: {url} ({att})",
    "Your latest payroll statement is ready. Open the attached file and enable editing to view your payslip. File: {att}",
    "Remittance advice for your recent payment is attached. Please open the file to confirm receipt: {att}",
]

MAL_URLS = [
    "http://parcel-tracking-note.com/label.zip",
    "http://office-docs-share.com/view?doc=scan",
    "http://invoices-secure-doc.com/invoice",
]
MAL_ATTS = [
    "invoice_4821.exe",
    "scan_document.docm",
    "shipping_label.zip",
    "payslip_october.xlsm",
    "remittance.js",
]
PHISH_URLS = [
    "http://micr0soft-account.com/verify",
    "http://paypa1-secure.com/login",
    "http://acme-corp-verify.com/reset",
    "http://app1eid-login.com/confirm",
    "http://bank-of-secure-login.com/auth",
]
SPAM_URLS = [
    "http://shopnow-megastore.com/sale",
    "http://healthsupplements.biz/order",
    "http://casino-royale-win.net/bonus",
    "http://marketing-blast.info/promo",
]


def _rows_for(
    rng: random.Random,
    category: str,
    senders: list[tuple[str, str]],
    subjects: list[str],
    bodies: list[str],
    count: int,
    urls: list[str] | None = None,
    atts: list[str] | None = None,
) -> list[dict]:
    rows = []
    for _ in range(count):
        sender, display = rng.choice(senders)
        subject = rng.choice(subjects)
        body = rng.choice(bodies)
        url = rng.choice(urls) if urls else ""
        att = rng.choice(atts) if atts else ""
        body = body.replace("{url}", url).replace("{att}", att)
        # Light variation so the corpus is not perfectly templated.
        if rng.random() < 0.3:
            subject = subject + " " + rng.choice(["", "- please read", "(ref 4821)", "FW:"])
        rows.append(
            {
                "category": category,
                "sender": sender,
                "display_name": display,
                "subject": subject.strip(),
                "body": body.strip(),
                "attachment": att,
            }
        )
    return rows


def generate(per_category: int = 60, seed: int = 1337) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    rows += _rows_for(rng, "legitimate", LEGIT_SENDERS, LEGIT_SUBJECTS, LEGIT_BODIES, per_category)
    rows += _rows_for(rng, "phishing", PHISH_SENDERS, PHISH_SUBJECTS, PHISH_BODIES, per_category, urls=PHISH_URLS)
    rows += _rows_for(rng, "bec", BEC_SENDERS, BEC_SUBJECTS, BEC_BODIES, per_category)
    rows += _rows_for(rng, "spam", SPAM_SENDERS, SPAM_SUBJECTS, SPAM_BODIES, per_category, urls=SPAM_URLS)
    rows += _rows_for(rng, "scam", SCAM_SENDERS, SCAM_SUBJECTS, SCAM_BODIES, per_category)
    rows += _rows_for(rng, "malicious", MAL_SENDERS, MAL_SUBJECTS, MAL_BODIES, per_category, urls=MAL_URLS, atts=MAL_ATTS)
    rng.shuffle(rows)
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["category", "sender", "display_name", "subject", "body", "attachment"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic email dataset")
    parser.add_argument("--per-category", type=int, default=60)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "sample_emails.csv",
    )
    args = parser.parse_args()
    rows = generate(args.per_category, args.seed)
    write_csv(rows, args.out)
    print(f"Wrote {len(rows)} synthetic rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
