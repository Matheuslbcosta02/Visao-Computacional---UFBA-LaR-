#1º etapa - Leitura e padronizar video
import csv
import math
import os
import time
import cv2
import matplotlib.pyplot as plt
import numpy as np

# ============================================================================
# 1. CONFIGURAÇÕES E PARÂMETROS GERAIS DO PROJETO
# ============================================================================

# Resolução de referência na qual H_L foi calibrada (Eq. 3 do roteiro)
REF_LARGURA = 3840.0
REF_ALTURA = 2160.0

# Fator de escala para processamento (1.0 = original; 0.5 = metade da resolução)
# Reduzir para 0.5 acelera o processamento mantendo a precisão subpixel
ESCALA_PROCESSAMENTO = 0.5

# Matriz de Homografia H_L (Eq. 3 do roteiro - unidades em pixels e mm)
H_MATRIZ = np.array(
    [
        [0.0, -0.9102, 1952.5904],
        [-0.9236, 0.0, 1081.7977],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Inversa da Homografia para mapear Imagem (3840x2160) -> Mundo (mm)
H_INV = np.linalg.inv(H_MATRIZ)

# Limiares para segmentação do marcador vermelho: E_red = r - max(g, b)
EVIDENCIA_VERMELHO_MIN = 0.12

# Limites de área na resolução de referência 4K (serão reescalados automaticamente)
AREA_MIN_REF_4K = 1200
AREA_MAX_REF_4K = 25000

# Solidez mínima do blob (Área / Área Fecho Convexo) -> retângulo ~0.90, cruz ~0.50
SOLIDEZ_MIN_MARCADOR = 0.78

# Raio de exclusão ao redor do centro da imagem para rejeitar a cruz fixa (fração da largura)
RAIO_EXCLUSAO_CRUZ_REL = 0.055

# Comprimento do vetor de direção desenhado na imagem (em pixels na resolução de referência)
L_VETOR_DIRECAO_REF = 120.0


# ============================================================================
# 2. FUNÇÕES AUXILIARES DE ÂNGULO E PIPELINE
# ============================================================================

def normalizar_angulo(angulo_rad):
    """Normaliza um ângulo para o intervalo [-pi, pi]."""
    return math.atan2(math.sin(angulo_rad), math.cos(angulo_rad))


def segmentar_marcador_vermelho(frame_rgb):
    """Etapa 2: Segmentação do marcador vermelho por cromaticidade normalizada."""
    frame_float = frame_rgb.astype(np.float32)

    R = frame_float[:, :, 0]
    G = frame_float[:, :, 1]
    B = frame_float[:, :, 2]

    Y = R + G + B
    Y_seguro = np.where(Y == 0, 1e-6, Y)

    r = R / Y_seguro
    g = G / Y_seguro
    b = B / Y_seguro

    evidencia_vermelho = r - np.maximum(g, b)
    mascara = (evidencia_vermelho > EVIDENCIA_VERMELHO_MIN).astype(np.uint8) * 255

    return mascara, evidencia_vermelho


def filtrar_e_selecionar_blob(
    mascara_binaria,
    area_min,
    area_max,
    pos_anterior=None,
    dist_max_salto=None
):

    """Etapa 3: Operações morfológicas e seleção robusta do marcador do robô.

    Rejeita ruídos e a cruz vermelha central usando área, solidez,
    exclusão da região central e continuidade espacial.
    """
    h_img, w_img = mascara_binaria.shape

    # Abertura para eliminar pequenos ruídos espúrios
    kernel_abertura = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mascara_limpa = cv2.morphologyEx(
        mascara_binaria, cv2.MORPH_OPEN, kernel_abertura
    )

    # Fechamento para preencher eventuais falhas internas no marcador
    kernel_fechamento = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mascara_limpa = cv2.morphologyEx(
        mascara_limpa, cv2.MORPH_CLOSE, kernel_fechamento
    )

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mascara_limpa, connectivity=8
    )

    centro_x, centro_y = w_img / 2.0, h_img / 2.0
    raio_exclusao_cruz = RAIO_EXCLUSAO_CRUZ_REL * w_img

    candidatos = []

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if not (area_min <= area <= area_max):
            continue

        cx, cy = centroids[i]

        # 1. Rejeição espacial da cruz central fixa no piso
        dist_centro = math.hypot(cx - centro_x, cy - centro_y)
        if dist_centro < raio_exclusao_cruz:
            continue

        # 2. Rejeição morfológica pela solidez (cruz tem baixa solidez; retângulo tem alta)
        mascara_comp = (labels == i).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(
            mascara_comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not cnts:
            continue

        hull = cv2.convexHull(cnts[0])
        area_hull = cv2.contourArea(hull)
        if area_hull <= 0:
            continue

        solidez = area / area_hull
        if solidez < SOLIDEZ_MIN_MARCADOR:
            continue

        # Distância até a detecção válida anterior (se houver)
        dist_prev = (
            math.hypot(cx - pos_anterior[0], cy - pos_anterior[1])
            if pos_anterior is not None
            else 0.0
        )

        candidatos.append((i, area, solidez, dist_prev, (cx, cy)))

    melhor_label = None

    if candidatos:
        if pos_anterior is not None and dist_max_salto is not None:
            # Filtra candidatos próximos à posição anterior para evitar saltos espúrios
            proximos = [c for c in candidatos if c[3] <= dist_max_salto]
            if proximos:
                # Escolhe o mais próximo da posição anterior
                proximos.sort(key=lambda x: x[3])
                melhor_label = proximos[0][0]
            else:
                # Se perdeu o rastreamento por vários quadros, pega o de maior área/solidez
                candidatos.sort(key=lambda x: x[1] * x[2], reverse=True)
                melhor_label = candidatos[0][0]
        else:
            # Primeira detecção: prioriza maior área ponderada pela solidez
            candidatos.sort(key=lambda x: x[1] * x[2], reverse=True)
            melhor_label = candidatos[0][0]

    mascara_selecionada = np.zeros_like(mascara_limpa)
    valido = False

    if melhor_label is not None:
        mascara_selecionada[labels == melhor_label] = 255
        valido = True

    return mascara_selecionada, valido


def calcular_pose_imagem(mascara_marcador, theta_anterior=None):
    """Etapa 4: Extração da pose qI = [uc, vc, theta_I]^T via momentos.

    Resolve a ambiguidade de 180 graus usando continuidade temporal quando
    theta_anterior está disponível.
    """
    M = cv2.moments(mascara_marcador, binaryImage=True)
    if M['m00'] == 0:
        return None, None, None

    uc = M['m10'] / M['m00']
    vc = M['m01'] / M['m00']

    mu20 = M['mu20'] / M['m00']
    mu02 = M['mu02'] / M['m00']
    mu11 = M['mu11'] / M['m00']

    # Orientação bruta do eixo principal em [-pi/2, pi/2]
    theta_bruto = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)

    if theta_anterior is None:
        theta_I = normalizar_angulo(theta_bruto)
    else:
        # Avalia os dois sentidos possíveis do eixo (theta_bruto e theta_bruto + pi)
        cand_1 = normalizar_angulo(theta_bruto)
        cand_2 = normalizar_angulo(theta_bruto + math.pi)

        diff_1 = abs(normalizar_angulo(cand_1 - theta_anterior))
        diff_2 = abs(normalizar_angulo(cand_2 - theta_anterior))

        theta_I = cand_1 if diff_1 <= diff_2 else cand_2

    return uc, vc, theta_I


def calcular_pose_mundo(uc_4k, vc_4k, theta_I, H_inv, l_pixels=L_VETOR_DIRECAO_REF):
    """Etapa 5: Transformação por Homografia (Eqs. 4-6) -> qW = [XW, YW, psi]^T.

    Recebe (uc_4k, vc_4k) na escala de referência 3840x2160 e retorna XW, YW em mm.
    """
    # 1. Centroide em coordenadas homogêneas -> Plano do Mundo
    p1_homog = np.array([uc_4k, vc_4k, 1.0], dtype=np.float64)
    P1_w_raw = H_inv @ p1_homog

    Xw = float(P1_w_raw[0] / P1_w_raw[2])
    Yw = float(P1_w_raw[1] / P1_w_raw[2])

    # 2. Segundo ponto deslocado ao longo de theta_I -> Plano do Mundo
    u2_4k = uc_4k + l_pixels * math.cos(theta_I)
    v2_4k = vc_4k + l_pixels * math.sin(theta_I)

    p2_homog = np.array([u2_4k, v2_4k, 1.0], dtype=np.float64)
    P2_w_raw = H_inv @ p2_homog

    Xw2 = float(P2_w_raw[0] / P2_w_raw[2])
    Yw2 = float(P2_w_raw[1] / P2_w_raw[2])

    # 3. Orientação no mundo psi (radianos)
    psi = math.atan2(Yw2 - Yw, Xw2 - Xw)

    return Xw, Yw, psi


# ============================================================================
# 3. PROCESSAMENTO PRINCIPAL DO VÍDEO E GERAÇÃO DE RESULTADOS
# ============================================================================

def processar_video_robo(
    caminho_video_entrada,
    caminho_video_saida,
    pasta_resultados='resultados',
    nome_experimento='video_1',
):
    os.makedirs(pasta_resultados, exist_ok=True)
    cap = cv2.VideoCapture(caminho_video_entrada)

    if not cap.isOpened():
        print(f'Erro ao abrir o vídeo: {caminho_video_entrada}')
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_quadros = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    largura_orig = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    altura_orig = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    largura_proc = int(largura_orig * ESCALA_PROCESSAMENTO)
    altura_proc = int(altura_orig * ESCALA_PROCESSAMENTO)

    # Fatores de conversão da resolução processada -> resolução 4K da matriz H_L
    fator_u_para_4k = REF_LARGURA / largura_proc
    fator_v_para_4k = REF_ALTURA / altura_proc
    fator_area = (largura_proc * altura_proc) / (REF_LARGURA * REF_ALTURA)

    area_min = max(20, AREA_MIN_REF_4K * fator_area)
    area_max = AREA_MAX_REF_4K * fator_area
    dist_max_salto = 0.15 * largura_proc
    l_vetor_proc = L_VETOR_DIRECAO_REF / fator_u_para_4k

    print(
        f'\n=== Processando: {caminho_video_entrada} ===\n'
        f'Original: {largura_orig}x{altura_orig} | '
        f'Processamento: {largura_proc}x{altura_proc} | '
        f'FPS: {fps:.2f} | Quadros: {total_quadros}'
    )

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_video = cv2.VideoWriter(
        caminho_video_saida, fourcc, fps, (largura_proc, altura_proc)
    )

    # Estruturas de armazenamento temporal
    tempo_hist = []
    uc_hist, vc_hist, theta_hist = [], [], []
    Xw_hist, Yw_hist, psi_hist = [], [], []
    validade_hist = []
    tempos_quadro_ms = []

    pos_anterior = None
    theta_anterior = None
    direcao_inicial_calibrada = False
    quadro_idx = 0

    # Quadros escolhidos para salvar os exemplos intermediários do relatório
    quadros_exemplo = {
        int(total_quadros * 0.15),
        int(total_quadros * 0.50),
        int(total_quadros * 0.85),
    }

    while True:
        ret, frame_bgr_orig = cap.read()
        if not ret:
            break

        t_inicio_proc = time.perf_counter()
        t_atual = quadro_idx / fps

        if ESCALA_PROCESSAMENTO != 1.0:
            frame_bgr = cv2.resize(
                frame_bgr_orig,
                (largura_proc, altura_proc),
                interpolation=cv2.INTER_AREA,
            )
        else:
            frame_bgr = frame_bgr_orig

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # Etapa 2: Segmentação
        mascara_binaria, evidencia_vermelho = segmentar_marcador_vermelho(frame_rgb)

        # Etapa 3: Filtragem morfológica e seleção do marcador
        mascara_marcador, valido = filtrar_e_selecionar_blob(
            mascara_binaria,
            area_min=area_min,
            area_max=area_max,
            pos_anterior=pos_anterior,
            dist_max_salto=dist_max_salto,
        )

        frame_desenho = frame_bgr.copy()

        if valido:
            uc, vc, theta_I = calcular_pose_imagem(
                mascara_marcador, theta_anterior=theta_anterior
            )

            if uc is not None:
                # Calibração automática do sentido (frente do robô) pelo deslocamento inicial
                if not direcao_inicial_calibrada and pos_anterior is not None:
                    dx = uc - pos_anterior[0]
                    dy = vc - pos_anterior[1]
                    deslocamento = math.hypot(dx, dy)
                    if deslocamento > (0.005 * largura_proc):
                        angulo_movimento = math.atan2(dy, dx)
                        # Se o vetor apontar para trás (> 90 deg do movimento), inverte 180 deg
                        if abs(normalizar_angulo(theta_I - angulo_movimento)) > (math.pi / 2.0):
                            theta_I = normalizar_angulo(theta_I + math.pi)
                            # Corrige os poucos quadros anteriores antes da calibração
                            for idx_fix in range(len(theta_hist)):
                                if validade_hist[idx_fix] == 1:
                                    theta_hist[idx_fix] = normalizar_angulo(
                                        theta_hist[idx_fix] + math.pi
                                    )
                        direcao_inicial_calibrada = True

                pos_anterior = (uc, vc)
                theta_anterior = theta_I

                # Converte coordenadas da imagem processada para escala 4K de H_L
                uc_4k = uc * fator_u_para_4k
                vc_4k = vc * fator_v_para_4k

                # Etapa 5: Pose no Mundo (mm e rad)
                Xw, Yw, psi = calcular_pose_mundo(
                    uc_4k, vc_4k, theta_I, H_INV, l_pixels=L_VETOR_DIRECAO_REF
                )

                tempo_hist.append(t_atual)
                uc_hist.append(uc_4k)
                vc_hist.append(vc_4k)
                theta_hist.append(theta_I)
                Xw_hist.append(Xw)
                Yw_hist.append(Yw)
                psi_hist.append(psi)
                validade_hist.append(1)

                # Sobreposições visuais no vídeo
                cv2.circle(
                    frame_desenho, (int(uc), int(vc)), 5, (255, 255, 0), -1
                )
                u_fim = int(uc + l_vetor_proc * math.cos(theta_I))
                v_fim = int(vc + l_vetor_proc * math.sin(theta_I))
                cv2.arrowedLine(
                    frame_desenho,
                    (int(uc), int(vc)),
                    (u_fim, v_fim),
                    (0, 255, 255),
                    2,
                    tipLength=0.25,
                )

                cnts, _ = cv2.findContours(
                    mascara_marcador, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(frame_desenho, cnts, -1, (0, 255, 0), 2)

                cv2.putText(
                    frame_desenho,
                    f'qI: ({uc_4k:.0f}, {vc_4k:.0f} px, {math.degrees(theta_I):.1f} deg)',
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    frame_desenho,
                    f'qW: ({Xw:.0f}, {Yw:.0f} mm, {math.degrees(psi):.1f} deg)',
                    (20, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2,
                )
            else:
                valido = False

        if not valido:
            tempo_hist.append(t_atual)
            uc_hist.append(np.nan)
            vc_hist.append(np.nan)
            theta_hist.append(np.nan)
            Xw_hist.append(np.nan)
            Yw_hist.append(np.nan)
            psi_hist.append(np.nan)
            validade_hist.append(0)

            cv2.putText(
                frame_desenho,
                'DETECCAO INVALIDA / FALHA',
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )

        t_fim_proc = time.perf_counter()
        tempos_quadro_ms.append((t_fim_proc - t_inicio_proc) * 1000.0)

        # Salva figuras intermediárias obrigatórias do relatório (Item 2)
        if quadro_idx in quadros_exemplo:
            fig_ex, axes = plt.subplots(1, 3, figsize=(15, 4.5))
            axes[0].imshow(frame_rgb)
            axes[0].set_title(f'Quadro RGB (t = {t_atual:.2f}s)')
            axes[0].axis('off')

            im = axes[1].imshow(evidencia_vermelho, cmap='magma', vmin=-0.05, vmax=0.35)
            axes[1].set_title('Evidência de vermelho r - max(g, b)')
            axes[1].axis('off')
            plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

            axes[2].imshow(cv2.cvtColor(frame_desenho, cv2.COLOR_BGR2RGB))
            axes[2].set_title('Componente, centroide e orientação')
            axes[2].axis('off')

            plt.tight_layout()
            plt.savefig(
                os.path.join(
                    pasta_resultados,
                    f'{nome_experimento}_exemplo_quadro_{quadro_idx}.png',
                ),
                dpi=200,
            )
            plt.close(fig_ex)

        out_video.write(frame_desenho)
        quadro_idx += 1

    cap.release()
    out_video.release()

    # ========================================================================
    # 4. PÓS-PROCESSAMENTO ANGULAR E MÉTRICAS QUANTITATIVAS
    # ========================================================================

    # Recalcula psi para garantir consistência caso os primeiros quadros tenham sido ajustados
    for k in range(len(validade_hist)):
        if validade_hist[k] == 1:
            _, _, psi_hist[k] = calcular_pose_mundo(
                uc_hist[k], vc_hist[k], theta_hist[k], H_INV
            )

    theta_deg = np.degrees(theta_hist)
    psi_deg = np.degrees(psi_hist)

    qtd_validos = int(sum(validade_hist))
    qtd_falhas = total_quadros - qtd_validos
    taxa_deteccao = (qtd_validos / total_quadros) * 100.0 if total_quadros > 0 else 0.0
    tempo_medio_ms = float(np.mean(tempos_quadro_ms))

    print(f'Concluído ({nome_experimento}):')
    print(f'  - Quadros válidos: {qtd_validos}/{total_quadros} ({taxa_deteccao:.2f}%)')
    print(f'  - Falhas de detecção: {qtd_falhas}')
    print(f'  - Tempo médio por quadro: {tempo_medio_ms:.2f} ms')

    # Exporta CSV para entrega (Item 5 da Entrega)
    caminho_csv = os.path.join(pasta_resultados, f'{nome_experimento}_dados.csv')
    with open(caminho_csv, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(
            ['tempo_s', 'uc_px', 'vc_px', 'theta_I_rad', 'Xw_mm', 'Yw_mm', 'psi_rad', 'valido']
        )
        for k in range(len(tempo_hist)):
            writer.writerow(
                [
                    f'{tempo_hist[k]:.4f}',
                    f'{uc_hist[k]:.2f}',
                    f'{vc_hist[k]:.2f}',
                    f'{theta_hist[k]:.4f}',
                    f'{Xw_hist[k]:.2f}',
                    f'{Yw_hist[k]:.2f}',
                    f'{psi_hist[k]:.4f}',
                    validade_hist[k],
                ]
            )

    # ========================================================================
    # 5. GERAÇÃO DOS GRÁFICOS OBRIGATÓRIOS DO RELATÓRIO
    # ========================================================================

    # Gráfico 1: Evolução temporal de q_I, q_W e Validade (Itens 4, 5 e 7)
    fig1, axs = plt.subplots(4, 2, figsize=(14, 12), sharex=True)

    axs[0, 0].plot(tempo_hist, uc_hist, 'b-')
    axs[0, 0].set_ylabel('u_c [px]')
    axs[0, 0].set_title('Pose no Plano da Imagem (q_I)')
    axs[0, 0].grid(True)

    axs[1, 0].plot(tempo_hist, vc_hist, 'g-')
    axs[1, 0].set_ylabel('v_c [px]')
    axs[1, 0].grid(True)

    axs[2, 0].plot(tempo_hist, theta_deg, 'r-')
    axs[2, 0].set_ylabel('theta_I [graus]')
    axs[2, 0].grid(True)

    axs[3, 0].step(tempo_hist, validade_hist, 'k-', where='mid')
    axs[3, 0].set_ylabel('Validade [0/1]')
    axs[3, 0].set_xlabel('Tempo [s]')
    axs[3, 0].set_ylim([-0.1, 1.2])
    axs[3, 0].grid(True)

    axs[0, 1].plot(tempo_hist, Xw_hist, 'b-')
    axs[0, 1].set_ylabel('X_W [mm]')
    axs[0, 1].set_title('Pose no Plano do Mundo (q_W)')
    axs[0, 1].grid(True)

    axs[1, 1].plot(tempo_hist, Yw_hist, 'g-')
    axs[1, 1].set_ylabel('Y_W [mm]')
    axs[1, 1].grid(True)

    axs[2, 1].plot(tempo_hist, psi_deg, 'r-')
    axs[2, 1].set_ylabel('psi [graus]')
    axs[2, 1].grid(True)

    axs[3, 1].step(tempo_hist, validade_hist, 'k-', where='mid')
    axs[3, 1].set_ylabel('Validade [0/1]')
    axs[3, 1].set_xlabel('Tempo [s]')
    axs[3, 1].set_ylim([-0.1, 1.2])
    axs[3, 1].grid(True)

    plt.tight_layout()
    plt.savefig(
        os.path.join(pasta_resultados, f'{nome_experimento}_series_temporais.png'),
        dpi=200,
    )
    plt.close(fig1)

    # Gráfico 2: Trajetória 2D no Plano do Mundo com Início, Fim e Setas (Item 6)
    Xw_arr = np.array(Xw_hist)
    Yw_arr = np.array(Yw_hist)
    psi_arr = np.array(psi_hist)
    indices_validos = np.where(~np.isnan(Xw_arr))[0]

    fig2 = plt.figure(figsize=(8, 8))
    plt.plot(Xw_arr, Yw_arr, 'k-', alpha=0.5, label='Trajetória')

    if len(indices_validos) > 0:
        idx_ini = indices_validos[0]
        idx_fim = indices_validos[-1]

        plt.scatter(
            Xw_arr[idx_ini], Yw_arr[idx_ini], color='green', s=120, marker='o', zorder=5, label='Início'
        )
        plt.scatter(
            Xw_arr[idx_fim], Yw_arr[idx_fim], color='red', s=120, marker='X', zorder=5, label='Fim'
        )

        # Subamostra pontos válidos para desenhar pequenas setas de orientação
        passo_seta = max(1, len(indices_validos) // 25)
        idx_setas = indices_validos[::passo_seta]
        U_dir = np.cos(psi_arr[idx_setas])
        V_dir = np.sin(psi_arr[idx_setas])

        plt.quiver(
            Xw_arr[idx_setas],
            Yw_arr[idx_setas],
            U_dir,
            V_dir,
            color='blue',
            scale=22,
            width=0.004,
            label='Orientação (psi)',
        )

    plt.title(f'Trajetória 2D no Plano do Mundo - {nome_experimento}')
    plt.xlabel('X_W [mm]')
    plt.ylabel('Y_W [mm]')
    plt.axis('equal')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        os.path.join(pasta_resultados, f'{nome_experimento}_trajetoria_2d.png'),
        dpi=200,
    )
    plt.close(fig2)

    return {
        'experimento': nome_experimento,
        'total_quadros': total_quadros,
        'validos': qtd_validos,
        'falhas': qtd_falhas,
        'taxa_deteccao': taxa_deteccao,
        'tempo_medio_ms': tempo_medio_ms,
        'Xw': Xw_arr,
        'Yw': Yw_arr,
    }


# ============================================================================
# EXECUÇÃO DO SCRIPT NOS DOIS VÍDEOS
# ============================================================================

if __name__ == '__main__':
    # Ajuste os nomes dos arquivos de entrada conforme salvos na sua pasta
    res1 = processar_video_robo(
        caminho_video_entrada='video1.MP4',
        caminho_video_saida='resultados/resultado_robo_1.mp4',
        pasta_resultados='resultados',
        nome_experimento='video_1',
    )

    res2 = processar_video_robo(
        caminho_video_entrada='video2.MP4',
        caminho_video_saida='resultados/resultado_robo_2.mp4',
        pasta_resultados='resultados',
        nome_experimento='video_2',
    )

    # Gráfico comparativo das trajetórias dos dois vídeos (Item 9 do Relatório)
    if res1 is not None and res2 is not None:
        fig_comp = plt.figure(figsize=(8, 8))
        plt.plot(res1['Xw'], res1['Yw'], 'b-', linewidth=2, label='Vídeo 1')
        plt.plot(res2['Xw'], res2['Yw'], 'm--', linewidth=2, label='Vídeo 2')
        plt.title('Comparação das Trajetórias no Plano do Mundo')
        plt.xlabel('X_W [mm]')
        plt.ylabel('Y_W [mm]')
        plt.axis('equal')
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig('resultados/comparacao_trajetorias.png', dpi=200)
        plt.close(fig_comp)