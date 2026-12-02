"""Create a one-sheet research view without changing source answers or teacher scores."""
import argparse
import hashlib
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.table import Table, TableStyleInfo

COLUMNS = [
    'ID_Siswa', 'Nama Sekolah', 'No_Soal', 'Pertanyaan', 'Kunci_Jawaban', 'Jawaban',
    'Skor_Isi', 'Skor_Organisasi', 'Skor_Tata_Bahasa', 'Skor_Mekanik', 'Skor_Total',
]


def build(source, target):
    if source.resolve() == target.resolve():
        raise ValueError('Versi ringkas harus berkas terpisah; sumber eksperimen tidak ditimpa.')
    original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    source_book = load_workbook(source, read_only=True, data_only=True)
    try:
        iterator = iter(source_book['Sheet1'].values)
        header = next(iterator)
        records = [dict(zip(header, row)) for row in iterator if any(v is not None for v in row)]
    finally:
        source_book.close()
    values = [[row[name] for name in COLUMNS] for row in records]
    keys = [(row['ID_Siswa'], row['No_Soal']) for row in records]
    assert len(keys) == len(set(keys)), 'ID_Siswa + No_Soal harus unik.'
    assert len(records) == 2690 and len({r['ID_Siswa'] for r in records}) == 269
    assert all(sum(r[k] for k in ['Skor_Isi', 'Skor_Organisasi', 'Skor_Tata_Bahasa', 'Skor_Mekanik']) == r['Skor_Total'] for r in records)
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = 'Sheet1'
    sheet.append(COLUMNS)
    for row in values:
        sheet.append(row)
    sheet.freeze_panes = 'D2'
    sheet.sheet_view.zoomScale = 85
    widths = [18, 27, 10, 50, 65, 75, 13, 20, 21, 17, 15]
    for column, width in zip('ABCDEFGHIJK', widths):
        sheet.column_dimensions[column].width = width
    for cell in sheet[1]:
        cell.font = Font(name='Calibri', size=11, bold=True, color='FFFFFF')
        cell.fill = PatternFill('solid', fgColor='28594C')
        cell.alignment = Alignment(vertical='center', wrap_text=True)
    sheet.row_dimensions[1].height = 32
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.font = Font(name='Calibri', size=11)
            cell.alignment = Alignment(vertical='top', wrap_text=cell.column in (2, 4, 5, 6),
                                       horizontal='center' if cell.column in (3, 7, 8, 9, 10, 11) else 'left')
            if isinstance(cell.value, str):
                cell.data_type = 's'
        sheet.row_dimensions[row[0].row].height = 60
    table = Table(displayName='DatasetAES', ref=f'A1:K{sheet.max_row}')
    table.tableStyleInfo = TableStyleInfo(name='TableStyleMedium2', showRowStripes=True)
    sheet.add_table(table)
    workbook.properties.title = 'Dataset AES Empat Sekolah — Ringkas'
    workbook.properties.description = 'Satu baris per jawaban; kunci gabungan ID_Siswa dan No_Soal.'
    target.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(target)
    check = load_workbook(target, read_only=True, data_only=True)
    try:
        assert check.sheetnames == ['Sheet1']
        output = list(check['Sheet1'].values)
        assert list(output[0]) == COLUMNS
        assert [list(row) for row in output[1:]] == values
    finally:
        check.close()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original_hash
    zeros = sum(any(row[c] == 0 for c in COLUMNS[6:10]) for row in records)
    print('PASS single sheet, 11 columns, 2690 answers/269 students, unique composite key, exact source values; zero answers:', zeros)
    print('Output:', target)
    print('SHA256:', hashlib.sha256(target.read_bytes()).hexdigest())
    print('Original unchanged:', original_hash)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('datasets/penelitian/Dataset_AES_4Sekolah.xlsx'))
    parser.add_argument('--output', type=Path, default=Path('datasets/penelitian/Dataset_AES_4Sekolah_Ringkas.xlsx'))
    args = parser.parse_args()
    build(args.source, args.output)
