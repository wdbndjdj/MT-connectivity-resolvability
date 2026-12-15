"""Rebuild a working copy of the MT benchmark. Default: read-only verification."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['SOURCE_DATE_EPOCH'] = '0'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ.setdefault('MPLBACKEND','Agg')

ROOT = Path(__file__).resolve().parent


def run(*cmd):
    print('Running', *cmd, flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def calc(script, *other):
    run(sys.executable, '-B', '-u', script+'.py', *other)


def original_forward(pilot=False):
    if pilot:
        for script in ('mt2d_pair','connectivity','tm_check','bridge_control','tm_fv'):
            calc('pilot/'+script)
    for script in ('design','forward_te','forward_tm','supplement_te','supplement_tm'):
        calc(script)
    calc('offgrid_forward')
    calc('offgrid_forward','--confirm')
    calc('cover_library')
    calc('fv3d_run')


def analyse(retrain=False):
    for script in ('decision','controls','audit','audit_core_rule','classify'):
        calc(script)
    if retrain:
        calc('probability')
    for script in ('fv3d_review','fv3d_transfer','fv3d_direct'):
        calc(script)
    if not (ROOT/'data/source/edis.zip').is_file():
        sys.exit('Missing bundled EDI archive. Restore data/source/edis.zip first.')
    calc('field','--extract','--cache','data/source')
    for script in ('field_certificate','robust','robust_check','robust_offgrid',
                   'robust_attribution','offgrid_test','cover_test','figures','extension_figures'):
        calc(script)


def extensions():
    calc('strike_forward','--workers','5')
    calc('strike_sweep')
    calc('smooth_inversion_compare','--workers','5','--check')
    calc('smooth_sensitivity','--only','refined','--workers','5')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',nargs='?',choices=['verify','analysis','extensions','full','paper'],default='verify')
    p.add_argument('--retrain',action='store_true',help='Regenerate probabilities in the analysis stage')
    p.add_argument('--pilot',action='store_true',help='Regenerate the pilot tables in the full stage')
    p.add_argument('--modal',action='store_true',help='Recompute the independent cosine TM benchmark')
    p.add_argument('--replay',action='store_true',help='Recompute predicted data for the smooth images')
    args = p.parse_args()
    if args.stage=='paper':
        out = ROOT/'output/pdf'
        out.mkdir(parents=True,exist_ok=True)
        if not shutil.which('tectonic'):
            sys.exit('Install Tectonic or compile manuscript.tex and validation.tex twice with XeLaTeX.')
        calc('format_refs')
        for file in ('manuscript.tex','validation.tex'):
            run('tectonic','--keep-logs','-o',str(out),file)
        return
    if args.stage=='full':
        original_forward(args.pilot)
    if args.stage in ('full','analysis'):
        analyse(args.retrain or args.stage=='full')
    if args.stage in ('full','extensions'):
        extensions()
    if args.stage=='analysis':
        calc('strike_sweep')
        calc('smooth_inversion_compare','--plot-only')
    calc('verify', *(['--modal'] if args.modal else []))
    calc('verify_upgrade')
    if args.stage=='verify':
        calc('verify_controls')
        calc('pilot/verify_provenance')
        calc('verify_wave4')
        run(sys.executable, '-B', '-u', 'wave5/verify_wave5.py', '--stored-only')
    if args.replay:
        calc('smooth_inversion_compare','--replay','--workers','1')


if __name__=='__main__':
    if not __debug__:
        sys.exit('Verification needs Python assertions; disable optimization.')
    main()
