"""
Script auxiliar para geração de tiles histopatológicos sintéticos (Mock H&E)
utilizado exclusivamente para testes automatizados e validação ponta a ponta.
"""

from pathlib import Path
import numpy as np
from PIL import Image


def create_mock_dataset(base_dir: Path):
    base_dir.mkdir(parents=True, exist_ok=True)
    
    classes = ["normal", "tumor"]
    for cls in classes:
        cls_dir = base_dir / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        
        for i in range(1, 6):
            # Cria tile com coloração típica de H&E (tecido celular válido)
            # Tons de rosa (Eosina: citoplasma) e roxo/azul escuro (Hematoxilina: núcleos)
            arr = np.full((256, 256, 3), (230, 180, 210), dtype=np.uint8)
            
            # Adiciona estruturas semelhantes a núcleos celulares (alta basofilia / roxo escuro)
            np.random.seed(i * 10)
            nuclei_x = np.random.randint(20, 236, size=40)
            nuclei_y = np.random.randint(20, 236, size=40)
            for x, y in zip(nuclei_x, nuclei_y):
                arr[y-4:y+4, x-4:x+4] = (90, 40, 120)
                
            img = Image.fromarray(arr)
            img.save(cls_dir / f"tile_{cls}_{i:03d}.png")

    # Adiciona tiles com artefatos de fundo (vidro transparente de lâmina branca / sem tecido)
    artifact_dir = base_dir / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    
    for j in range(1, 3):
        # Fundo de lâmina: branco estourado com ligeiro ruído de poeira (Saturacão ~ 0, Valor ~ 1.0)
        arr_glass = np.random.randint(245, 255, size=(256, 256, 3), dtype=np.uint8)
        img_glass = Image.fromarray(arr_glass)
        img_glass.save(artifact_dir / f"background_glass_{j:03d}.png")

    print(f"Mock dataset criado em: {base_dir}")


if __name__ == "__main__":
    create_mock_dataset(Path("data_sample"))
