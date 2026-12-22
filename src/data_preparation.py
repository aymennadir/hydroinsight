"""
Script de préparation des données : conversion XLSX -> CSV consolidé
Datasets : Pluie journalière Tachfine + Situation des barrages Tensift
Source : data.gov.ma
"""
import os
import glob
import re
import pandas as pd
import openpyxl

RAW_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')
os.makedirs(PROCESSED_DIR, exist_ok=True)


def parse_rainfall_file(filepath):
    """Parse un fichier XLSX de pluie journalière Tachfine."""
    wb = openpyxl.load_workbook(filepath, data_only=True)
    ws = wb[wb.sheetnames[0]]

    year_str = None
    for row in ws.iter_rows(min_row=1, max_row=5, values_only=True):
        for cell in row:
            if cell and 'hydrologique' in str(cell).lower():
                pass
            if cell and re.match(r'\d{4}/\d{4}', str(cell).strip()):
                year_str = str(cell).strip()
            elif cell and re.match(r'\d{4}$', str(cell).strip()):
                year_str = str(cell).strip()

    filename = os.path.basename(filepath)
    year_match = re.search(r'(\d{4})[_-](\d{4})', filename)
    single_year_match = re.search(r'_(\d{4})\.xlsx$', filename)

    if year_match:
        start_year = int(year_match.group(1))
    elif single_year_match:
        start_year = int(single_year_match.group(1))
    elif year_str and '/' in year_str:
        start_year = int(year_str.split('/')[0])
    else:
        start_year = 2000

    months_order = [
        'Septembre', 'Octobre', 'Novembre', 'Décembre',
        'Janvier', 'Février', 'Mars', 'Avril',
        'Mai', 'Juin', 'Juillet', 'Août'
    ]
    month_numbers = [9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8]

    header_row = None
    for row_idx, row in enumerate(ws.iter_rows(min_row=1, max_row=15, values_only=True), 1):
        row_vals = [str(v).strip() if v else '' for v in row]
        if any('jour' in v.lower() for v in row_vals) and any('sept' in v.lower() for v in row_vals):
            header_row = row_idx
            break

    if header_row is None:
        return pd.DataFrame()

    records = []
    for row in ws.iter_rows(min_row=header_row + 1, max_row=ws.max_row, values_only=True):
        row_vals = list(row)
        day = None
        for v in row_vals[:2]:
            if v is not None and isinstance(v, (int, float)) and 1 <= v <= 31:
                day = int(v)
                break

        if day is None:
            continue

        for i, month_name in enumerate(months_order):
            col_idx = i + 2
            if col_idx < len(row_vals):
                val = row_vals[col_idx]
                month_num = month_numbers[i]
                year = start_year if month_num >= 9 else start_year + 1

                if val is None or str(val).strip() in ('', 'T', '-', '--'):
                    pluie = 0.0
                else:
                    try:
                        pluie = float(val)
                    except (ValueError, TypeError):
                        pluie = 0.0

                try:
                    date = pd.Timestamp(year=year, month=month_num, day=day)
                    records.append({
                        'date': date,
                        'station': 'Tachfine',
                        'pluie_mm': pluie,
                        'annee_hydrologique': f'{start_year}/{start_year+1}',
                        'mois': month_num,
                        'jour': day
                    })
                except ValueError:
                    pass

    return pd.DataFrame(records)


def parse_barrage_file(filepath):
    """Parse un fichier XLSX de situation des barrages Tensift."""
    wb = openpyxl.load_workbook(filepath, data_only=True)
    ws = wb[wb.sheetnames[0]]

    filename = os.path.basename(filepath)
    rows_data = list(ws.iter_rows(min_row=1, max_row=ws.max_row, values_only=True))

    barrages = []
    capacites = []
    header_row_idx = None

    for idx, row in enumerate(rows_data[:5]):
        row_vals = [v for v in row if v is not None]
        str_vals = [str(v).strip() for v in row_vals]
        if any('yacoub' in s.lower() for s in str_vals):
            for v in row:
                if v and isinstance(v, str) and v.strip():
                    barrages.append(v.strip())
        if any('capacit' in str(v).lower() for v in row_vals if v):
            for v in row:
                if isinstance(v, (int, float)):
                    capacites.append(v)
        if any('jour' in str(v).lower() for v in row_vals if v):
            header_row_idx = idx

    if header_row_idx is None:
        return pd.DataFrame()

    dam_names = ['Yacoub El Mansour', 'Lalla Takerkoust',
                 'Mohamed Ben Slimane', 'Abou El Abess', 'My Abderrahmane']

    month_map = {
        'aout': 8, 'sept': 9, 'oct': 10, 'nov': 11, 'dec': 12,
        'jan': 1, 'fev': 2, 'mar': 3, 'avr': 4, 'mai': 5, 'juin': 6, 'juil': 7
    }
    month_num = None
    year = 2026
    for key, val in month_map.items():
        if key in filename.lower():
            month_num = val
            break
    if month_num is None:
        month_num = 9

    records = []
    for row in rows_data[header_row_idx + 1:]:
        row_vals = list(row)
        if row_vals[0] is None or not isinstance(row_vals[0], (int, float)):
            continue
        day = int(row_vals[0])
        if day < 1 or day > 31:
            continue

        try:
            date = pd.Timestamp(year=year, month=month_num, day=day)
        except ValueError:
            continue

        for i, dam_name in enumerate(dam_names):
            reserve_col = 1 + i * 2
            taux_col = 2 + i * 2
            if reserve_col < len(row_vals) and taux_col < len(row_vals):
                reserve = row_vals[reserve_col]
                taux = row_vals[taux_col]
                if reserve is not None and isinstance(reserve, (int, float)):
                    cap = capacites[i] if i < len(capacites) else None
                    records.append({
                        'date': date,
                        'barrage': dam_name,
                        'reserve_mm3': float(reserve),
                        'taux_remplissage': float(taux) if isinstance(taux, (int, float)) else None,
                        'capacite_mm3': cap,
                        'mois': month_num,
                        'jour': day
                    })

    return pd.DataFrame(records)


def main():
    print("=" * 60)
    print("PRÉPARATION DES DONNÉES")
    print("=" * 60)

    print("\n--- Traitement des fichiers de pluie ---")
    pluie_files = sorted(glob.glob(os.path.join(RAW_DIR, 'pluie_tachfine_*.xlsx')))
    print(f"Fichiers trouvés : {len(pluie_files)}")

    all_pluie = []
    for f in pluie_files:
        df = parse_rainfall_file(f)
        if not df.empty:
            all_pluie.append(df)
            print(f"  {os.path.basename(f)}: {len(df)} enregistrements")

    if all_pluie:
        df_pluie = pd.concat(all_pluie, ignore_index=True)
        df_pluie = df_pluie.drop_duplicates(subset=['date', 'station']).sort_values('date')
        output_path = os.path.join(PROCESSED_DIR, 'pluie_tachfine.csv')
        df_pluie.to_csv(output_path, index=False)
        print(f"\nTotal pluie : {len(df_pluie)} enregistrements")
        print(f"Période : {df_pluie['date'].min()} -> {df_pluie['date'].max()}")
        print(f"Sauvegardé : {output_path}")

    print("\n--- Traitement des fichiers de barrages ---")
    barrage_files = sorted(glob.glob(os.path.join(RAW_DIR, 'barrages_tensift_*.xlsx')))
    print(f"Fichiers trouvés : {len(barrage_files)}")

    all_barrages = []
    for f in barrage_files:
        df = parse_barrage_file(f)
        if not df.empty:
            all_barrages.append(df)
            print(f"  {os.path.basename(f)}: {len(df)} enregistrements")

    if all_barrages:
        df_barrages = pd.concat(all_barrages, ignore_index=True)
        df_barrages = df_barrages.drop_duplicates().sort_values(['barrage', 'date'])
        output_path = os.path.join(PROCESSED_DIR, 'barrages_tensift.csv')
        df_barrages.to_csv(output_path, index=False)
        print(f"\nTotal barrages : {len(df_barrages)} enregistrements")
        print(f"Barrages : {df_barrages['barrage'].unique().tolist()}")
        print(f"Sauvegardé : {output_path}")

    print("\n" + "=" * 60)
    print("PRÉPARATION TERMINÉE")
    print("=" * 60)


if __name__ == '__main__':
    main()
