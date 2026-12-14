# Dashboards dinâmicos — o painel que nasce junto com o incidente

> Este doc cobre `generate_grafana_dashboard` em [`tools/aiops_tools.py`](../tools/aiops_tools.py) e o arquivo [`incident_dashboard.json`](../incident_dashboard.json). Antes, leia [01 · NL2PromQL e alerta preditivo](./01-nl2promql-e-alerta-preditivo.md).
>
> **Em 30 segundos**
>
> - No meio de um incidente, montar um dashboard no Grafana leva de 15 a 30 minutos, e esse tempo entra no MTTR.
> - **Dashboard dinâmico**: a IA lê o contexto do incidente e gera o painel certo (métricas, logs, traces) em segundos.
> - Um dashboard do Grafana é só **JSON**: título + lista de painéis, cada um com tipo e consulta.
> - No Nexus, a tool monta um JSON fixo com o título do incidente e grava `incident_dashboard.json` no disco.
> - O passo seguinte (enviar pela API do Grafana) fica de exercício.

---

## O que é

**Analogia: a sala de crise montada antes de você chegar.** Num incêndio, os bombeiros chegam e a planta do prédio, os hidrantes e as saídas já estão na mesa. Ninguém perde 20 minutos procurando o mapa. O dashboard dinâmico é a mesa já arrumada para **este** incidente.

```text
contexto: "Disk Saturation"
      │
      ▼
generate_grafana_dashboard
      │  monta { title, panels: [ previsão de disco, pico de erro ] }
      ▼
incident_dashboard.json ──(import manual ou API)──► Grafana
```

| Painel estático (pré-montado) | Painel dinâmico (gerado) |
| --- | --- |
| Genérico, mostra "tudo" | Só o que importa para este incidente |
| Alguém mantém | Nasce e morre com o incidente |
| Bom para o dia a dia | Bom para a crise |

> ✅ **Checkpoint**: dashboard é dado (JSON), e dado a IA gera. O ganho está em cortar o tempo de "montar a visão" durante a crise.

---

## Como está no projeto

```python
# tools/aiops_tools.py
@tool("generate_grafana_dashboard")
def generate_grafana_dashboard(incident_context: str):
    """
    Aula 5.3: Cria o JSON de um Dashboard Dinâmico no Grafana focado no incidente atual
    e salva o arquivo diretamente no disco.
    """
    import json
    import os
    
    dashboard_json = {
        "title": f"Dynamic Incident Dashboard: {incident_context}",
        "panels": [
            {
                "title": "Disk Usage Prediction", 
                "type": "timeseries", 
                "targets": [{"expr": "node_filesystem_avail_bytes"}]
            },
            {
                "title": "Error Rate Spike", 
                "type": "stat", 
                "targets": [{"expr": "rate(http_requests_total{status='500'}[5m])"}]
            }
        ]
    }
    
    # 1. Transforma o dicionário Python em uma string JSON formatada
    json_formatted = json.dumps(dashboard_json, indent=2)
    
    # 2. Define o nome do arquivo
    filename = "incident_dashboard.json"
    
    # 3. Salva o arquivo fisicamente na mesma pasta onde o script está rodando
    with open(filename, "w") as f:
        f.write(json_formatted)
        
    return f"✅ Dashboard gerado com sucesso! O arquivo '{filename}' foi salvo no disco pronto para importação no Grafana."
```

| Campo | Significado no Grafana |
| --- | --- |
| `title` | Nome do dashboard; aqui leva o contexto do incidente |
| `panels[].type` | Visualização: `timeseries` (gráfico no tempo), `stat` (número grande) |
| `panels[].targets[].expr` | A consulta PromQL que alimenta o painel |

O que é dinâmico aqui é **só o título**. Os painéis são sempre os mesmos dois. O modelo decide **quando** chamar a tool e com qual contexto; a forma do JSON é fixa. Pela mesma razão do template de manifesto do [projeto 02](../../02-kubernetes-gitops-e-troubleshooting/docs/01-manifestos-k8s-e-gitops.md#gerar-o-manifesto): JSON gerado por código nunca sai quebrado.

### Para importar

```bash
docker run -d -p 3000:3000 --name meu-grafana grafana/grafana
# http://localhost:3000 → Dashboards → New → Import → cole o JSON
```

---

## ⚠️ Pegadinhas

- **Esqueleto, não dashboard completo.** O JSON não tem `datasource`, posição (`gridPos`) nem versão de schema. Dependendo da versão do Grafana, a importação pede ajustes ou os painéis aparecem sem dados até você escolher a fonte.
- **Grava no diretório atual.** Rodou de `labs/`? O arquivo vai para `labs/incident_dashboard.json`. E cada execução sobrescreve o anterior.
- **Contexto do usuário no título.** `incident_context` vai direto para o JSON. Num sistema real, sanitize o texto antes de enviá-lo a outra API.
- **"Dinâmico" pode ser só o nome.** Ao avaliar uma ferramenta de "dashboards por IA", pergunte o que muda de um incidente para outro. Aqui, só o título.

---

## 🧪 Exercício

1. Faça a tool escolher os painéis pelo contexto: "disk" → painéis de disco; "error" → painéis de erro e latência; ambos → os dois.
2. Envie o dashboard direto para o Grafana em vez de gravar arquivo: `POST /api/dashboards/db` com `{"dashboard": {...}, "overwrite": true}` e um token de service account no header `Authorization: Bearer ...`.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Geração do JSON | [`tools/aiops_tools.py`](../tools/aiops_tools.py) | `generate_grafana_dashboard` |
| Saída | [`incident_dashboard.json`](../incident_dashboard.json) | `title`, `panels`, `targets` |
| Pedido do dashboard | [`labs/lab05_aiops.py`](../labs/lab05_aiops.py) | Passo 3 da tarefa |

---

⬅️ Anterior: [01 · NL2PromQL e alerta preditivo](./01-nl2promql-e-alerta-preditivo.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [03 · ChatOps com Streamlit](./03-chatops-com-streamlit.md)**
