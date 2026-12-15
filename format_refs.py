"""Emit natbib-compatible author-year reference lists from the three small BibTeX files.

The generated .tex lists ship with the sources. Rerun after changing citations
or bibliography. No TeX style downloads or proprietary fonts are required.
This parser is for the braced fields of this archive, not arbitrary BibTeX.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BIB = ('refs.bib','methods.bib','data/field_refs.bib')
SHORT = {
    'Scientific Reports': 'Sci. Rep.',
    'Exploration Geophysics': 'Explor. Geophys.',
    'Journal of Geophysical Research: Solid Earth':'J. Geophys. Res. Solid Earth',
    'Journal of Geophysics and Engineering':'J. Geophys. Eng.',
    'Geophysical Journal International':'Geophys. J. Int.',
    'Electronic Journal of Statistics':'Electron. J. Stat.',
    'Mathematical Programming':'Math. Program.',
    'Journal of the American Statistical Association':'J. Am. Stat. Assoc.',
    'Proceedings of the National Academy of Sciences':'Proc. Natl. Acad. Sci. USA',
    'IEEE Transactions on Antennas and Propagation':'IEEE Trans. Antennas Propag.'
}


def parse():
    out = {}
    for name in BIB:
        data = (ROOT/name).read_text(encoding='utf-8')
        for record in data.split('@')[1:]:
            header, body = record.split(',', 1)
            kind, key = header.split('{')
            vals = {}
            for match in re.finditer(r'(?:^|,)\s*(\w+)\s*=\s*\{', body):
                n, k = 1, match.end()
                while n > 0:
                    n += int(body[k]=='{')-int(body[k]=='}')
                    k += 1
                vals[match[1]] = body[match.end():k-1]
            assert key not in out
            out[key] = dict(kind=kind, **vals)
    return out


def names(field):
    result = []
    for s in field.split(' and '):
        family, given = s.split(', ')
        initials = ''.join('-'.join(p[0]+'.' for p in v.split('-')) for v in given.split())
        result.append((family, family+', '+initials))
    return result


def joined(author):
    return author[0] if len(author)==1 else ', '.join(author[:-1])+r' \& '+author[-1]


def entry(key, r):
    family, author = zip(*names(r['author']))
    short = joined(family) if len(family)<3 else family[0]+r' et~al.'
    year, title = r['year'], r['title']
    lines = [r'\bibitem['+short+'('+year+')]'+'{'+key+'}',
             (r'\textup{[dataset]} ' if key in ('peacock2024', 'wu2026data') else '')+joined(author)+', '+year+'. '+title+(' ' if title.endswith('?') else ', ')]
    if r['kind']=='article':
        journal = SHORT.get(r['journal'], r['journal'])
        journal = re.sub(r"Annales de l'Institut Henri .*", "Ann. Inst. H. Poincaré Probab. Stat.", journal)
        lines[-1] += r'\textit{'+journal+r'}, \textbf{'+r['volume']+'}, '+r['pages']+'.'
    elif r['kind']=='inproceedings':
        lines[-1] += r'in \textit{'+r['booktitle']+'}, '+r'Vol.~'+r['volume']+', pp.~'+r['pages']
        if 'editor' in r:
            lines[-1] += ', eds '+joined([u[1] for u in names(r['editor'])])
        lines[-1] += ', '+r['publisher']+(', '+r['address'] if 'address' in r else '')+'.'
    elif r['kind']=='techreport':
        lines[-1] += ', '.join([r['number'],r['institution'],r['note']])+'.'
    elif r['kind']=='misc':
        lines[-1] += r['howpublished']+'.'
    else:
        raise ValueError(key)
    if 'doi' in r:
        lines[-1] += r' \paperdoi{'+r['doi']+'}.'
    elif 'url' in r:
        lines[-1] += r' \url{'+r['url']+'}.'
    return '\n'.join(lines)


def citations(text):
    return {v.strip() for keys in re.findall(r'\\cite[pt](?:\[[^\]]*\]){0,2}\{([^}]+)\}', text)
            for v in keys.split(',')}


def render(file):
    records = parse()
    found = citations((ROOT/(file+'.tex')).read_text(encoding='utf-8'))
    assert found and found<=records.keys(), found-records.keys()
    order = sorted(found, key=lambda k:(records[k]['author'].lower(),records[k]['year']))
    items = [entry(k,records[k]) for k in order]
    return '\n\n'.join([r'\begin{thebibliography}{99}', *items, r'\end{thebibliography}'])+'\n'


if __name__=='__main__':
    for name in ('manuscript','validation'):
        b = render(name)
        (ROOT/(name+'_refs.tex')).write_text(b, encoding='utf-8', newline='\n')
        print(name,b.count(r'\bibitem'),'references')
