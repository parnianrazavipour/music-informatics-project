import os
import xml.etree.ElementTree as ET

import pandas as pd


ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
DATA = os.path.join(ROOT, 'ExtendedBallroomData')

LABELS = {'Chacha': 'ChaChaCha', 'Jive': 'Jive', 'Quickstep': 'Quickstep', 'Rumba': 'Rumba',
          'Samba': 'Samba', 'Tango': 'Tango', 'Viennesewaltz': 'VienneseWaltz',
          'Waltz': 'Waltz', 'Slowwaltz': 'Waltz'}


def read_metadata():
    root = ET.parse(os.path.join(DATA, 'extendedballroom_v1.1.xml')).getroot()
    rows, links = [], []
    for genre in root:
        for song in genre.findall('song'):
            rows.append({'id': song.get('id'), 'folder': genre.tag, 'style': genre.tag,
                         'bpm_label': float(song.get('bpm')) if song.get('bpm') else None,
                         'album': song.get('album'), 'artist': song.get('artist'), 'title': song.get('title')})
            for child in song:
                links.append((song.get('id'), child.get('id')))
    return pd.DataFrame(rows), links


def duplicate_groups(ids, links):
    parent = {i: i for i in ids}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in links:
        if a in parent and b in parent:
            parent[find(a)] = find(b)
    return {i: find(i) for i in ids}


def ballroom_ids():
    folder = os.path.join(ROOT, 'BallroomData')
    names = [n for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d))
             for n in os.listdir(os.path.join(folder, d)) if n.startswith('Media-')]
    return {n[6:12] for n in names}


def make_clips():
    meta, links = read_metadata()
    groups = duplicate_groups(meta['id'], links)
    meta['group_id'] = meta['id'].map(groups)
    meta['filename'] = meta['id'] + '.mp3'
    meta['in_ballroom'] = meta['id'].isin(ballroom_ids())
    meta['exists'] = [os.path.exists(os.path.join(DATA, f, n)) for f, n in zip(meta['folder'], meta['filename'])]
    clips = meta[meta['style'].isin(LABELS)].copy()
    clips['label'] = clips['style'].map(LABELS)
    return clips.reset_index(drop=True)


if __name__ == '__main__':
    clips = make_clips()
    clips.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'clips.csv'), index=False)
    print(clips['label'].value_counts().to_string())
    print('clips', len(clips), '| audio present', clips['exists'].sum(), '| duplicate groups', clips['group_id'].nunique(),
          '| also in Ballroom', clips['in_ballroom'].sum(), '| albums', clips['album'].nunique())
