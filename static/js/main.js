document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('simulator-form');
    const resultBox = document.getElementById('result-box');
    const resultPlaceholder = document.getElementById('result-placeholder');
    const resultDetails = document.getElementById('result-details');
    const predictionText = document.getElementById('prediction-text');
    const probabilityText = document.getElementById('probability-text');
    const modelUsedText = document.getElementById('model-used');
    const submitBtn = document.getElementById('submit-btn');

    // Perfis predefinidos extraídos diretamente da base de dados para garantir previsões corretas
    const presets = {
        normal: {
            packet_size: 0.405154,
            inter_arrival_time: 0.620362,
            src_port: 62569,
            dst_port: 443,
            packet_count_5s: 0.857143,
            mean_packet_size: 0.0,
            spectral_entropy: 0.834066,
            frequency_band_energy: 0.534891,
            protocol_type: 'UDP',
            src_ip: '192.168.1.2',
            dst_ip: 'Outro',
            tcp_flags: []
        },
        attack: {
            packet_size: 0.382963,
            inter_arrival_time: 0.781494,
            src_port: 49095,
            dst_port: 80,
            packet_count_5s: 0.071429,
            mean_packet_size: 0.0,
            spectral_entropy: 0.067443,
            frequency_band_energy: 0.469169,
            protocol_type: 'TCP',
            src_ip: '192.168.1.3',
            dst_ip: '192.168.1.6',
            tcp_flags: ['FIN']
        }
    };

    // Função para aplicar perfil de tráfego nos inputs do formulário
    window.loadPreset = (type) => {
        const preset = presets[type];
        if (!preset) return;

        // Preenche campos numéricos e textuais
        for (const [key, value] of Object.entries(preset)) {
            if (key === 'tcp_flags') {
                // Desmarca todas as flags TCP
                document.querySelectorAll('input[name="tcp_flags"]').forEach(cb => {
                    cb.checked = value.includes(cb.value);
                });
            } else {
                const el = document.getElementById(key);
                if (el) el.value = value;
            }
        }

        // Adiciona efeito visual rápido
        const card = document.getElementById('simulator-card');
        card.style.transform = 'scale(1.01)';
        setTimeout(() => card.style.transform = 'none', 150);
    };

    // Submissão assíncrona do formulário
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        // Exibe feedback visual de carregamento
        submitBtn.disabled = true;
        submitBtn.innerHTML = `<span class="spinner-border spinner-border-sm" role="status" aria-hidden="true"></span> Processando...`;
        
        // Reúne valores das flags TCP marcadas
        const tcp_flags = [];
        document.querySelectorAll('input[name="tcp_flags"]:checked').forEach(cb => {
            tcp_flags.push(cb.value);
        });

        // Monta o objeto de dados a ser enviado
        const formData = {
            model: document.getElementById('model').value,
            packet_size: parseFloat(document.getElementById('packet_size').value),
            inter_arrival_time: parseFloat(document.getElementById('inter_arrival_time').value),
            src_port: parseInt(document.getElementById('src_port').value),
            dst_port: parseInt(document.getElementById('dst_port').value),
            packet_count_5s: parseFloat(document.getElementById('packet_count_5s').value),
            mean_packet_size: parseFloat(document.getElementById('mean_packet_size').value),
            spectral_entropy: parseFloat(document.getElementById('spectral_entropy').value),
            frequency_band_energy: parseFloat(document.getElementById('frequency_band_energy').value),
            protocol_type: document.getElementById('protocol_type').value,
            src_ip: document.getElementById('src_ip').value,
            dst_ip: document.getElementById('dst_ip').value,
            tcp_flags: tcp_flags
        };

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(formData)
            });

            const result = await response.json();
            
            if (response.ok && result.status === 'success') {
                // Remove placeholder e exibe área de detalhes
                resultPlaceholder.classList.add('d-none');
                resultDetails.classList.remove('d-none');
                
                // Configura as classes e cores dinâmicas baseadas na classificação
                resultBox.className = 'result-box'; // reseta classes extras
                
                if (result.prediction === 'Ataque') {
                    resultBox.classList.add('attack');
                    predictionText.innerText = '⚠️ DETECTADO: ATAQUE!';
                    predictionText.className = 'text-neon-red fs-3 fw-bold';
                    probabilityText.innerHTML = `Nível de Confiança: <span class="text-neon-red">${result.probability}%</span>`;
                } else {
                    resultBox.classList.add('normal');
                    predictionText.innerText = '✅ SEGURO: TRÁFEGO NORMAL';
                    predictionText.className = 'text-neon-green fs-3 fw-bold';
                    probabilityText.innerHTML = `Nível de Confiança: <span class="text-neon-green">${result.probability}%</span>`;
                }
                
                modelUsedText.innerText = result.model;
                
                // Aplica indicador do modelo
                if (result.model.includes('Adaline')) {
                    modelUsedText.className = 'model-indicator indicator-adaline';
                } else {
                    modelUsedText.className = 'model-indicator indicator-mlp';
                }
            } else {
                alert(`Erro: ${result.error || 'Falha desconhecida no servidor'}`);
            }
        } catch (err) {
            console.error('Erro na requisição:', err);
            alert('Não foi possível conectar ao servidor Flask. Certifique-se de que ele está ativo.');
        } finally {
            // Restaura o botão de submissão
            submitBtn.disabled = false;
            submitBtn.innerHTML = 'Simular Previsão';
        }
    });

    // Inicializa carregando o preset Normal
    loadPreset('normal');
});
