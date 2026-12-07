"""Rebuild the official two-volume ZIP as a normalized single-volume ZIP64 archive."""
from pathlib import Path
import shutil, struct, zipfile
ROOT=Path(r'C:\Users\SYTEC\Documents\Codex\2026-12-06\re\work\uniqueship_audio')
PART0=ROOT/'allclass_5hours.z01'; PART1=ROOT/'allclass_5hours.zip'; RAW=ROOT/'allclass_5hours_joined.zip'; OUT=ROOT/'allclass_5hours_repacked.zip'
SIZE0=PART0.stat().st_size; PREFIX=SIZE0-4
with RAW.open('rb') as f:
    end=min(RAW.stat().st_size,1024*1024); f.seek(RAW.stat().st_size-end); tail=f.read(); epos=RAW.stat().st_size-end+tail.rfind(b'PK\x05\x06')
    if epos<0: raise RuntimeError('EOCD not found')
    f.seek(epos); e=bytearray(f.read(22))
    locpos=epos-20; f.seek(locpos); loc=bytearray(f.read(20))
    if loc[:4]!=b'PK\x06\x07': raise RuntimeError('ZIP64 locator absent')
    loc_disk,loc_off,ndisks=struct.unpack_from('<IQI',loc,4)
    if loc_disk!=1 or ndisks!=2: raise RuntimeError(f'Unexpected locator values {loc_disk}/{ndisks}')
    zpos_raw=SIZE0+loc_off; f.seek(zpos_raw); z=bytearray(f.read(56))
    if z[:4]!=b'PK\x06\x06': raise RuntimeError('ZIP64 EOCD absent')
    fields=struct.unpack('<4sQ2H2I4Q',z)
    _,recsize,made,needed,disk,cd_disk,n_disk,n_all,cdsize,cd_off=fields
    if (disk,cd_disk)!=(1,1) or n_disk!=n_all: raise RuntimeError('Unexpected ZIP64 disk fields')
    cd_raw=SIZE0+cd_off
    cd_new=PREFIX+cd_off
    print(f'archive entries={n_all}; central directory={cdsize} bytes; test volume counts begin',flush=True)
    f.seek(cd_raw); central=bytearray(); counts={0:0,1:0}; converted=0
    for i in range(n_all):
        h=bytearray(f.read(46))
        if len(h)!=46 or h[:4]!=b'PK\x01\x02': raise RuntimeError(f'Bad central record {i}')
        fname_len,extra_len,comment_len=struct.unpack_from('<3H',h,28)
        fname=f.read(fname_len); extra=bytearray(f.read(extra_len)); comment=f.read(comment_len)
        disk_start=struct.unpack_from('<H',h,34)[0]
        if disk_start not in (0,1): raise RuntimeError(f'Unsupported disk start {disk_start} in record {i}')
        counts[disk_start]+=1
        rel32=struct.unpack_from('<I',h,42)[0]
        new_offset=(rel32-4) if disk_start==0 and rel32!=0xffffffff else (rel32+PREFIX if disk_start==1 and rel32!=0xffffffff else None)
        if disk_start==0 and new_offset is not None and new_offset<0: raise RuntimeError('Invalid first-volume offset')
        need_zip64=(rel32==0xffffffff or new_offset is None or new_offset>0xffffffff)
        zip64_found=False; p=0; rebuilt=bytearray()
        while p<len(extra):
            if p+4>len(extra): raise RuntimeError(f'Malformed extra in record {i}')
            tag,n=struct.unpack_from('<HH',extra,p); data=bytes(extra[p+4:p+4+n])
            if p+4+n>len(extra): raise RuntimeError(f'Malformed extra length in record {i}')
            if tag==0x0001:
                if zip64_found: raise RuntimeError(f'Duplicate ZIP64 extra in record {i}')
                zip64_found=True
                usize32,csize32=struct.unpack_from('<II',h,24)
                prefix_len=(8 if usize32==0xffffffff else 0)+(8 if csize32==0xffffffff else 0)
                if len(data)<prefix_len: raise RuntimeError(f'ZIP64 size values truncated in record {i}')
                size_values=data[:prefix_len]
                rest=data[prefix_len:]
                if rel32==0xffffffff:
                    if len(rest)<8: raise RuntimeError(f'ZIP64 local offset missing in record {i}')
                    old_offset=struct.unpack_from('<Q',rest,0)[0]
                    new_offset=old_offset-4 if disk_start==0 else old_offset+PREFIX
                    rest=rest[8:]
                if struct.unpack_from('<H',h,34)[0]==0xffff:
                    if len(rest)<4: raise RuntimeError(f'ZIP64 disk number missing in record {i}')
                    disk_value=struct.unpack_from('<I',rest,0)[0]
                    if disk_value not in (0,1): raise RuntimeError(f'Unexpected ZIP64 disk number {disk_value}')
                    rest=rest[4:]
                if need_zip64:
                    payload=size_values+struct.pack('<Q',new_offset)+rest
                    rebuilt += struct.pack('<HH',tag,len(payload))+payload
                    converted += (rel32!=0xffffffff)
                else:
                    # Existing ZIP64 fields only encode sizes; preserve them.
                    rebuilt += struct.pack('<HH',tag,n)+data
            else:
                rebuilt += struct.pack('<HH',tag,n)+data
            p+=4+n
        if need_zip64 and not zip64_found:
            payload=struct.pack('<Q',new_offset)
            rebuilt += struct.pack('<HH',0x0001,len(payload))+payload
            converted += 1
        struct.pack_into('<H',h,34,0)
        struct.pack_into('<I',h,42,0xffffffff if new_offset>0xffffffff else new_offset)
        if len(rebuilt)>0xffff: raise RuntimeError(f'Extra data too large in record {i}')
        struct.pack_into('<H',h,30,len(rebuilt))
        central.extend(h); central.extend(fname); central.extend(rebuilt); central.extend(comment)
    if len(central)!=cdsize+converted*12: print('Central directory size changed:',cdsize,'->',len(central),'convertedOffsets',converted,flush=True)
    print('volume entry counts',counts,flush=True)
# Write one-volume archive: markerless local data, rebuilt central directory, ZIP64 EOCD, locator, EOCD.
new_z=bytearray(z)
struct.pack_into('<II',new_z,16,0,0)
struct.pack_into('<QQ',new_z,24,n_all,n_all)
struct.pack_into('<QQ',new_z,40,len(central),cd_new)
new_zpos=cd_new+len(central)
new_loc=bytearray(loc)
struct.pack_into('<IQI',new_loc,4,0,new_zpos,1)
new_e=bytearray(e)
struct.pack_into('<4H',new_e,4,0,0,n_all,n_all)
struct.pack_into('<I',new_e,12,len(central))
struct.pack_into('<I',new_e,16,0xffffffff if cd_new>0xffffffff else cd_new)
with OUT.open('wb') as dst:
    with PART0.open('rb') as src:
        src.seek(4); shutil.copyfileobj(src,dst,8*1024*1024)
    with PART1.open('rb') as src:
        remaining=cd_off
        while remaining:
            block=src.read(min(8*1024*1024,remaining))
            if not block: raise RuntimeError('Second volume ended before central directory')
            dst.write(block); remaining-=len(block)
    if dst.tell()!=cd_new: raise RuntimeError(f'Local-data output ends at {dst.tell()}, expected CD at {cd_new}')
    dst.write(central); dst.write(new_z); dst.write(new_loc); dst.write(new_e)
print('Rebuilt bytes',OUT.stat().st_size,flush=True)
with zipfile.ZipFile(OUT) as zf:
    names=zf.namelist(); print('Readable entries',len(names),'first names',names[:3],flush=True)
    samples=['allclass_5hours/fold_1/metadata_5s_test.csv','allclass_5hours/audio/passengership/20180517T042555.000Z_20180517T042600.000Z.wav','allclass_5hours/audio/passengership/20220515T113620.000Z_20220515T113625.000Z.wav']
    for name in samples:
        with zf.open(name) as member: head=member.read(64)
        print('Read sample',name,'header',head[:8].hex(), 'size',zf.getinfo(name).file_size,flush=True)



