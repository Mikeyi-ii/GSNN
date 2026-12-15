from __future__ import annotations
import argparse,re
from pathlib import Path

def words(text,label):
    body=text.split(label+':',1)[1]
    ends=[position for position in (body.find('.balign'),body.find('\n.text')) if position>=0]
    if ends: body=body[:min(ends)]
    out=re.findall(r'^\s*\.word\s+(.+?)\s*$',body,re.M)
    if len(out)>16: raise AssertionError(f'{label}: {len(out)} words exceeds table width 16')
    return out+['0']*(16-len(out))
def value(token):
    token=token.strip()
    if token.startswith('bank_'): return int(token[-1],16)*0x4000
    return int(token,0)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('assembly',type=Path); a=ap.parse_args()
    text=a.assembly.read_text(encoding='utf-8')
    out=words(text,'L.fused_conv_spatial_tile_00_output_table')
    assert len(out)==16,len(out)
    assert value(out[0])==0x38000,out[0]
    assert value(out[1])==0x3c000,out[1]
    # The 1x64x8x8 input occupies 8192 bytes at the default 0x00A00000 input base.
    assert value(out[2])==0x00A02000,out[2]
    assert value(out[3])==8,f'output lane width must be 8, got {out[3]}'
    assert value(out[4])==1,f'16 spatial halfwords / 8 - 1 must be 1, got {out[4]}'
    assert value(out[5])==16,out[5]
    print('conv3x3_pool_fused_small_spatial_output_table=PASS')
    return 0
if __name__=='__main__': raise SystemExit(main())