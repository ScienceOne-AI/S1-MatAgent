import numpy as np
import random
import asyncio
import socket
import logging
import gc
import json
import os
import hashlib
from pathlib import Path
from asyncio import AbstractEventLoop
from ase import units
from ase.md.langevin import Langevin
from mace.calculators import MACECalculator
from ase.calculators.calculator import Calculator
from ase.io import write
from ase.data import chemical_symbols, atomic_numbers
import ase
import torch

class ModelManager:
    def __init__(self):
        self.calc = None
        self.calc_ori = None
        self.model_info_ori = None
        self._initialized = False

    def initialize_models(self):
        if not self._initialized:
            from pathlib import Path
            model_path = Path(os.environ.get('MACE_MODEL_PATH', str(Path(__file__).resolve().parent / 'mace_finetuned.model'))).resolve(strict=True)
            self.model_info = {'path': str(model_path),
                               'sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
                               'device': os.environ.get('MACE_DEVICE', 'cuda:0'), 'dtype': 'float64', 'head': 'Default'}
            self.calc = MACECalculator(model_paths=str(model_path), default_dtype='float64', device=self.model_info['device'], head='Default')
            print('Loaded required fine-tuned MACE checkpoint: ' + json.dumps(self.model_info), flush=True)
            self._initialized = True

    def cleanup(self):
        """清理模型缓存"""
        torch.cuda.empty_cache()
        gc.collect()

# 初始化模型管理器
model_manager = ModelManager()
model_manager.initialize_models()

def compute_element_gradients(atoms_path, candidate=['Ni', 'Co', 'Ru', 'Pt', 'Fe', 'Mo', 'Cu', 'Pd', 'Ir', 'Rh']):
    try:
        # load atoms
        atoms = ase.io.read(atoms_path)
        Calculator.calculate(model_manager.calc, atoms)
        batch_base = model_manager.calc._atoms_to_batch(atoms)
        model = model_manager.calc.models[0]

        # build computational graph
        batch = model_manager.calc._clone_batch(batch_base)
        batch["node_attrs"] = batch["node_attrs"].detach().clone().requires_grad_()

        with torch.set_grad_enabled(True):
            out = model(
                batch.to_dict(),
                training=False,
                compute_force=False,
                compute_virials=False,
                compute_stress=False,
            )

            grad = torch.autograd.grad(
                out["energy"],
                batch["node_attrs"],
                retain_graph=False  # 不保留计算图
            )[0]

        my_atomic_numbers = atoms.get_atomic_numbers()
        z_table = model_manager.calc.z_table

        # calculate average gradient for each element type
        element_gradients = {}

        for e in candidate:
            i = atomic_numbers[e]
            element_indices = [j for j, an in enumerate(my_atomic_numbers) if an == i]
            if element_indices:
                element_grad = grad[element_indices, z_table.zs.index(i)].mean().item()
                element_gradients[e] = element_grad

        energy = out["energy"].item()

        return energy, element_gradients

    finally:
        # 显式清理
        locals_vars = ['batch', 'out', 'grad', 'batch_base', 'atoms']
        for var in locals_vars:
            if var in locals():
                del locals()[var]
        gc.collect()
        torch.cuda.empty_cache()

async def echo(connection: socket.socket, loop: AbstractEventLoop):
    try:
        while data := await loop.sock_recv(connection, 1024):
            if not data: 
                raise Exception('network error')
            data = data.decode('utf-8').strip()
            print(f"Received data {data}")
            
            if data == '__model_info__':
                await loop.sock_sendall(connection, (json.dumps({'ok': True, 'model': model_manager.model_info}) + '\n').encode())
                continue
            datas = data.split("####")
            print(datas)
            if len(datas) == 2:
                try:
                    if datas[1]=='gradient':
                        energy, gradients = compute_element_gradients(datas[0])
                    elif datas[1]=='energy_ori':
                        if model_manager.calc_ori is None:
                            model_path = Path(os.environ.get('MACE_ORIGINAL_MODEL_PATH', str(Path(__file__).resolve().parent / 'mace_agnesi_medium.model'))).resolve(strict=True)
                            model_manager.calc_ori = MACECalculator(model_paths=str(model_path), default_dtype='float64', device=model_manager.model_info['device'])
                            model_manager.model_info_ori = {'path': str(model_path), 'sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(), 'device': model_manager.model_info['device'], 'dtype': 'float64'}
                        atoms = ase.io.read(datas[0])
                        atoms.calc = model_manager.calc_ori
                        energy = atoms.get_potential_energy()
                        gradients = {}
                    else:
                        atoms = ase.io.read(datas[0])
                        atoms.calc = model_manager.calc
                        energy = atoms.get_potential_energy()
                        gradients = {}

                    response = {"ok": True, "energy": float(energy), "gradients": gradients, "model": model_manager.model_info_ori if datas[1]=='energy_ori' else model_manager.model_info}
                    print(f"Returned data {response}")
                    await loop.sock_sendall(connection, (json.dumps(response) + "\n").encode('utf-8'))

                except Exception as e:
                    logging.exception(f"Prediction error: {e}")
                    response = {"ok": False, "error": str(e)}
                    await loop.sock_sendall(connection, (json.dumps(response) + "\n").encode('utf-8'))
                finally:
                    # 每次请求后清理
                    if 'atoms' in locals():
                        del atoms
                    gc.collect()
                    torch.cuda.empty_cache()
            else:
                response = {"ok": False, "error": "Malformed request"}
                await loop.sock_sendall(connection, (json.dumps(response) + "\n").encode('utf-8'))
    except Exception as e:
        logging.exception(e)
    finally:
        connection.close()

async def periodic_cleanup(interval=600):
    """定期清理显存"""
    while True:
        await asyncio.sleep(interval)
        print("Performing periodic GPU memory cleanup...")
        model_manager.cleanup()

async def listen_for_connection(server_socket=None, loop: AbstractEventLoop=None):
    while True:
        connection, address = await loop.sock_accept(server_socket)
        connection.setblocking(False)
        print(f" Get a connection from {address}")
        asyncio.create_task(echo(connection, loop))

async def main(ip, port):
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_address = (ip, port)
    server_socket.setblocking(False)
    server_socket.bind(server_address)
    server_socket.listen(5)

    # 启动定期清理任务
    asyncio.create_task(periodic_cleanup())

    await listen_for_connection(server_socket, loop=asyncio.get_event_loop())

asyncio.run(main('127.0.0.1', int(os.environ.get('HEA_MACE_PORT', '40500'))))
