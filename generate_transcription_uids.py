import pandas as pd
from utils.tokenizer import CustomTokenizer

def generate_transcription_uids():
    """
    Generate transcription text and its corresponding UIDs for all rubbings.
    Merges results for the same rubbing name.
    """
    tokenizer = CustomTokenizer('data/国学大师/国学大师词典.json')
    mapping_path = 'data/国学大师/国学大师第四阶段映射结果.json'
    transcription_csv_path = 'data/国学大师/国学大师释文（过滤）.csv'

    # Load transcription CSV
    df = pd.read_csv(transcription_csv_path)

    # Group by rubbing name
    rub_data = {}

    for _, row in df.iterrows():
        source = row['来源']
        number = str(row['编号']).replace('.0', '')
        rub_name = f'{source}{number}'
        transcription = row['释文']

        if rub_name not in rub_data:
            rub_data[rub_name] = {'transcriptions': [], 'uids': set()}

        rub_data[rub_name]['transcriptions'].append(transcription)

        # Get UIDs from transcription
        try:
            uids = tokenizer.find_all_possible_uids(transcription, mapping_path)
            rub_data[rub_name]['uids'].update(uids)
        except Exception as e:
            pass

    # Build results
    results = []
    for rub_name, data in rub_data.items():
        # Join transcriptions with separator
        transcriptions_str = ' || '.join(data['transcriptions'])
        uids = sorted(data['uids'])

        results.append({
            '拓片': rub_name,
            '释文': transcriptions_str,
            'UID数量': len(uids),
            'UIDs': ','.join(uids) if uids else ''
        })

    # Sort by rubbing name
    results.sort(key=lambda x: x['拓片'])

    # Save to CSV
    result_df = pd.DataFrame(results)
    output_path = 'data/国学大师/释文_UID对照表.csv'
    result_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f'Results saved to {output_path}')

    # Print summary
    print(f'\nSummary:')
    print(f'Total rubbings: {len(results)}')
    print(f'Total UIDs found: {sum(r["UID数量"] for r in results)}')
    print(f'Rubbings with UIDs: {sum(1 for r in results if r["UID数量"] > 0)}')
    print(f'Rubbings without UIDs: {sum(1 for r in results if r["UID数量"] == 0)}')

    return result_df


if __name__ == '__main__':
    generate_transcription_uids()
