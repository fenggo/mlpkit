"""MACE training data — convert ASE trajectories to MACE extended XYZ format."""

import os

import numpy as np
from ase.io import write
from ase.io.trajectory import Trajectory

# 一次写入磁盘的帧数，避免一次性把整个数据集读进内存
BATCH_SIZE = 500


def _to_mace_atoms(atoms, config_type, energy_key, forces_key, stress_key,
                   write_stress=True):
    """把一帧 ASE Atoms 转成带 MACE 关键字的副本。"""
    out = atoms.copy()  # 不修改 Trajectory 中的原始帧

    try:
        energy = atoms.get_potential_energy()
    except Exception as exc:
        raise RuntimeError(f"无法读取能量: {exc}")
    out.info[energy_key] = float(energy)
    out.info["config_type"] = config_type

    try:
        forces = atoms.get_forces()
    except Exception:
        forces = None
    if forces is not None:
        out.arrays[forces_key] = np.asarray(forces, dtype=float)

    if write_stress and stress_key:
        try:
            stress = atoms.get_stress()
        except Exception:
            stress = None
        if stress is not None:
            out.info[stress_key] = np.asarray(stress, dtype=float)

    return out


def mace_convert(ts='', output='train_mace.xyz', config_type='auto',
                 energy_key='REF_energy', forces_key='REF_forces',
                 stress_key='REF_stress', no_stress=False,
                 skip_no_force=False, skip_no_stress=False, max_frames=0):
    """Convert ASE .traj files to MACE extended XYZ training format.

    Args:
        ts: space-separated trajectory prefixes (e.g. 'ct4 ct2'). Empty = all .traj
        output: output .xyz file (default: train_mace.xyz)
        config_type: 'auto' (from filename), 'traj' (full traj name), or custom string
        energy_key: energy key (default: REF_energy, MACE default)
        forces_key: forces key (default: REF_forces, MACE default)
        stress_key: stress key (default: REF_stress, MACE default)
        no_stress: omit stress data even if present
        skip_no_force: skip frames with no force data
        skip_no_stress: skip frames with no stress data
        max_frames: max frames per trajectory, 0 = all
    """
    cdir = os.getcwd()
    files = os.listdir(cdir)

    if ts:
        prefixes = ts.split()
        trajs = []
        for prefix in prefixes:
            for fil in files:
                if fil.startswith(prefix) and fil.endswith('.traj'):
                    if fil not in trajs:
                        trajs.append(fil)
    else:
        trajs = sorted([f for f in files if f.endswith('.traj')])

    if not trajs:
        print(f"Error: no .traj files found in {cdir}")
        if ts:
            print(f"  filter prefixes: {ts}")
        return

    print(f"Found {len(trajs)} trajectory file(s):")
    for t in trajs:
        print(f"  - {t}")
    print(f"Output: {output}\n")

    total_frames = 0
    total_stress = 0
    skipped = 0
    batch = []

    open(output, 'w').close()

    for traj_name in trajs:
        images = Trajectory(traj_name)
        n_frames = 0
        n_stress = 0
        n_skip = 0

        if config_type == 'auto':
            ct = traj_name[:-5]  # 去掉 .traj
        elif config_type == 'traj':
            ct = traj_name
        else:
            ct = config_type

        for atoms in images:
            if max_frames and n_frames >= max_frames:
                break

            try:
                forces = atoms.get_forces()
            except Exception:
                forces = None
            if skip_no_force and forces is None:
                n_skip += 1
                continue

            try:
                mace_atoms = _to_mace_atoms(
                    atoms, ct, energy_key, forces_key, stress_key,
                    write_stress=not no_stress,
                )
            except RuntimeError as exc:
                print(f"  Warning: skipped a frame of {traj_name} ({exc})")
                n_skip += 1
                continue

            if skip_no_stress and stress_key not in mace_atoms.info:
                n_skip += 1
                continue

            batch.append(mace_atoms)
            n_frames += 1
            total_frames += 1
            if stress_key in mace_atoms.info:
                n_stress += 1
                total_stress += 1

            if len(batch) >= BATCH_SIZE:
                write(output, batch, format='extxyz', append=True)
                batch.clear()

        skipped += n_skip
        print(f"  {traj_name}: {n_frames} frames ({n_stress} with stress)" +
              (f" (skipped {n_skip})" if n_skip else ""))

    if batch:
        write(output, batch, format='extxyz', append=True)

    print(f"\n✓  Written {total_frames} frames to {output} ({total_stress} with stress)")
    if skipped:
        print(f"   Skipped {skipped} frames")
    print(f"\nNext: mace_run_train --train_file={output} ...")
