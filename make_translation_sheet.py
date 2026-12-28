import os
import sys

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from load_data import load_scifact

OUT = os.path.join("translations", "scifact_test_fr.xlsx")

INSTRUCTIONS = [
    "How to translate",
    "",
    "1. Write the query the way a French student or researcher would actually type it.",
    "   Natural French, not word-for-word. Do NOT use Google Translate / DeepL.",
    "2. Keep technical terms that French researchers normally keep in English (e.g. 'machine learning' if that is what people really write).",
    "3. Use the Notes column for anything tricky: no standard French term, abbreviations, ambiguity, terms you looked up.",
    "4. Set Status to 'done' when finished, or 'check' if you want to come back to it.",
    "5. Never edit the query_id or English columns: they link your translation to the correct answers.",
]


def build(path=OUT):
    if os.path.exists(path):
        sys.exit(f"{path} already exists. Not overwriting it, so your translations are safe.")

    _, queries = load_scifact()
    wb = Workbook()

    ws = wb.active
    ws.title = "Translations"
    headers = ["#", "query_id", "English query", "French translation", "Notes", "Status"]
    ws.append(headers)
    for n, (qid, text) in enumerate(queries.items(), start=1):
        ws.append([n, qid, text, "", "", ""])

    head_fill = PatternFill("solid", fgColor="1F3864")
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = head_fill
        cell.alignment = Alignment(vertical="center")
    widths = {"A": 5, "B": 10, "C": 60, "D": 60, "E": 35, "F": 10}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "D2"

    status = DataValidation(type="list", formula1='"done,check"', allow_blank=True)
    ws.add_data_validation(status)
    status.add(f"F2:F{ws.max_row}")

    info = wb.create_sheet("Instructions")
    for line in INSTRUCTIONS:
        info.append([line])
    info["A1"].font = Font(bold=True, size=14)
    info.column_dimensions["A"].width = 120

    os.makedirs(os.path.dirname(path), exist_ok=True)
    wb.save(path)
    print(f"Created {path} with {len(queries)} queries")


if __name__ == "__main__":
    build()
