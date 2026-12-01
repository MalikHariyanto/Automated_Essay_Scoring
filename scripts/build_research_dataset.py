"""Merge the author's wide workbook with only SMKN 55 Jakarta from old data.

Input workbooks and the ID mapping stay private. The explicitly authorized
publication uses sequential student codes and preserves text and teacher scores.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

SCORES = ['Skor_Isi', 'Skor_Organisasi', 'Skor_Tata_Bahasa', 'Skor_Mekanik']
HEADER = ['ID_Jawaban', 'ID_Siswa', 'Email Address', 'Nama Sekolah', 'No_Soal',
          'Pertanyaan', 'Kunci_Jawaban', 'Jawaban', *SCORES, 'Skor_Total',
          'Status_Penilaian', 'Sumber', 'Baris_Sumber', 'Perlu_Konfirmasi_Nol']


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def merge(wide_path, old_path, output):
    books = [load_workbook(p, read_only=True, data_only=True) for p in (wide_path, old_path)]
    try:
        wide = list(books[0].active.values)
        old = list(books[1].active.values)
    finally:
        for book in books:
            book.close()
    if len(wide[0]) != 74 or wide[0][-1] != 'Total Nilai (100)':
        raise ValueError('Struktur workbook lebar berubah; periksa sumber.')
    old_rows = [(i, dict(zip(old[0], row))) for i, row in enumerate(old[1:], 2)
                if any(v is not None for v in row)]
    jakarta = [(i, row) for i, row in old_rows
               if str(row['Nama Sekolah']).strip() == 'SMKN 55 Jakarta']
    if not jakarta:
        raise ValueError('Tidak ada data SMKN 55 Jakarta.')
    result, mapping, seen = [], {}, set()

    def append(source, source_row, original_id, school, number, question, reference, answer, scores, total):
        identity = (source, str(school).strip(), str(original_id).strip())
        if not identity[-1]:
            raise ValueError('ID siswa kosong.')
        if identity not in mapping:
            mapping[identity] = f'AES-S{len(mapping) + 1:04d}'
        student = mapping[identity]
        if (student, number) in seen:
            raise ValueError('Siswa/nomor soal berulang; tidak dihapus diam-diam.')
        seen.add((student, number))
        if not 1 <= number <= 10:
            raise ValueError('Nomor soal di luar 1–10.')
        if any(not isinstance(t, str) or not t.strip() for t in (question, reference, answer)):
            raise ValueError('Soal/referensi/jawaban kosong atau bukan teks.')
        for score, maximum in zip(scores, [4, 2, 2, 2]):
            if isinstance(score, bool) or not isinstance(score, (int, float)) or int(score) != score or not 0 <= score <= maximum:
                raise ValueError('Skor sumber bukan integer pada rentang teramati.')
        if sum(scores) != total:
            raise ValueError('Subtotal sumber berbeda dari jumlah empat trait.')
        # The legacy group-column name remains compatible; it contains no email.
        result.append([f'{student}-Q{number:02d}', student, student, school, number,
                       question, reference, answer, *map(int, scores), int(total),
                       'Perlu konfirmasi nilai 0' if 0 in scores else 'Skor dari sumber',
                       source, source_row, 0 in scores])

    wide_students = 0
    for excel_row, row in enumerate(wide[2:], 3):
        if not any(v is not None for v in row):
            continue
        wide_students += 1
        subtotals = []
        for q in range(10):
            start = 3 + 7 * q
            reference, answer, *rest = row[start:start + 7]
            scores, total = rest[:4], rest[4]
            # Keep the question wording from its own workbook, including prefix.
            append('unggahan_2026-11-28', excel_row, row[1], row[2], q + 1,
                   wide[0][start], reference, answer, scores, total)
            subtotals.append(total)
        if sum(subtotals) != row[-1]:
            raise ValueError('Total 100 pada sumber berbeda dari jumlah subtotal.')
    for excel_row, row in jakarta:
        append('SMKN55_dari_dataset_lama', excel_row, row['Email Address'], row['Nama Sekolah'],
               int(row['No_Soal']), row['Pertanyaan'], row['Kunci_Jawaban'], row['Jawaban'],
               [row[k] for k in SCORES], row['Skor_Total'])

    by_student = defaultdict(list)
    for row in result:
        by_student[row[1]].append(row)
    if any(sorted(r[4] for r in rows) != list(range(1, 11)) for rows in by_student.values()):
        raise ValueError('Setiap siswa wajib mempunyai tepat sepuluh soal.')
    school_answers = Counter(row[3] for row in result)
    school_students = Counter(rows[0][3] for rows in by_student.values())
    zeros = [{'id_jawaban': r[0], 'sumber': r[14], 'baris_sumber': r[15], 'no_soal': r[4]}
             for r in result if r[16]]
    content = sha256(json.dumps(result, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    variants = {str(q): len({r[5] for r in result if r[4] == q}) for q in range(1, 11)}
    normalized_answers = Counter(' '.join(r[7].casefold().split()) for r in result)
    report = {
        'dataset_id': 'AES_4SEKOLAH_2026_12_01', 'status': 'acuan_dataset_penelitian_terbaru',
        'students': len(by_student), 'answers': len(result), 'questions_per_student': 10,
        'schools_students': dict(school_students), 'schools_answers': dict(school_answers),
        'sources': [{'role': 'semua_data_unggahan_baru', 'filename': Path(wide_path).name,
                     'sha256': digest(wide_path), 'students': wide_students},
                    {'role': 'hanya_SMKN55_Jakarta', 'filename': Path(old_path).name,
                     'sha256': digest(old_path), 'answers': len(jakarta)}],
        'old_other_school_rows_not_appended': len(old_rows) - len(jakarta),
        'content_sha256': content, 'zero_cases_preserved_pending_confirmation': zeros,
        'question_wording_variants': variants,
        'duplicate_answer_text_sets_retained': sum(n > 1 for n in normalized_answers.values()),
        'duplicate_policy': 'one row per student/question; identical text from different students retained',
        'identity_policy': 'source IDs/emails/timestamps replaced or omitted; no public mapping',
        'total_definition': 'sum of four teacher traits per answer; sum of ten subtotals per student',
        'score_policy': 'source values unchanged; zero validity pending, rubric minimum not redefined',
        'historical_results': 'E41 CV/test split and all old metrics remain tied to original 1340 answers',
        'future_model_request': 'four trait heads plus trained subtotal head and sum-of-traits comparator',
    }
    wb = Workbook()
    sheet = wb.active
    sheet.title = 'Sheet1'
    sheet.append(HEADER)
    for row in result:
        sheet.append(row)
    summary = wb.create_sheet('Total_per_Siswa')
    summary.append(['ID_Siswa', 'Nama Sekolah', 'Jumlah_Jawaban', 'Total_Nilai_100', 'Perlu_Konfirmasi_Nol'])
    for student, rows in by_student.items():
        summary.append([student, rows[0][3], len(rows), sum(r[12] for r in rows), any(r[16] for r in rows)])
    meta = wb.create_sheet('Metadata')
    meta.append(['field', 'value'])
    for key, value in report.items():
        meta.append([key, json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value])
    for ws in wb:
        for row in ws:
            for cell in row:
                if isinstance(cell.value, str):
                    cell.data_type = 's'  # Source text is text, never an Excel formula.
        ws.freeze_panes = 'A2'
        ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.font = Font(color='FFFFFF', bold=True)
            cell.fill = PatternFill('solid', fgColor='245A45')
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = 23
    for col in ('F', 'G', 'H'):
        sheet.column_dimensions[col].width = 70
    for row in sheet.iter_rows(min_row=2, min_col=6, max_col=8):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical='top')
    for row in range(2, sheet.max_row + 1):
        sheet.row_dimensions[row].height = 45
    meta.column_dimensions['B'].width = 105
    wb.properties.creator = 'AES Research Dataset'
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output)
    check = load_workbook(output, read_only=True, data_only=True)
    assert list(check['Sheet1'].values)[1:] == [tuple(r) for r in result]
    assert len(list(check['Total_per_Siswa'].values)) - 1 == len(by_student)
    check.close()
    report['workbook_sha256'] = digest(output)
    output.with_suffix('.manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ['dataset_id', 'students', 'answers', 'schools_students', 'workbook_sha256']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wide', required=True)
    parser.add_argument('--old', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    merge(args.wide, args.old, args.output)
