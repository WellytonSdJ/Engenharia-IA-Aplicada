# Self-healing — do diagnóstico ao manifesto corrigido

> Este doc cobre a segunda tarefa do [`lab04`](../labs/lab04_troubleshooting.py), a tool `suggest_fix` e o arquivo [`checkout-k8s-fix.yaml`](../checkout-k8s-fix.yaml). Antes, leia [03 · Troubleshooting](./03-troubleshooting-react-e-observabilidade.md).
>
> **Em 30 segundos**
>
> - **Self-healing** com IA: depois do diagnóstico, um agente gera a correção (aqui, um manifesto novo).
> - A saída de uma tarefa vira contexto da próxima: o arquiteto recebe o relatório do SRE e escreve o YAML.
> - A tarefa traz **regras estritas** (kind, imagem, porta, path da probe). Sem elas, o modelo inventa.
> - O "healing" deste lab termina no **arquivo**. Quem aplica é o humano (`kubectl apply`), e isso é bom.
> - Probes de verdade: readiness **e** liveness, com `initialDelaySeconds` para dar tempo ao container.

---

## O que é

**Analogia: o mecânico e o orçamento.** O mecânico (SRE) descobre o defeito. O orçamentista (arquiteto) escreve exatamente quais peças trocar. Você (humano) aprova e só então o carro vai para o elevador. Ninguém troca o motor sem você assinar.

```text
Task 1 (SRE)        relatório: causa raiz + sugestão
        │  (contexto automático no processo sequencial)
        ▼
Task 2 (Arquiteto)  regras estritas + write_file ─► checkout-k8s-fix.yaml
        │
        ▼
humano: revisa ─► kubectl apply -f checkout-k8s-fix.yaml ─► kubectl get pods
```

| Nível de autonomia | Quem aplica | Risco |
| --- | --- | --- |
| Sugere (texto) | Humano copia | Baixo, mas lento |
| **Gera o artefato** (este lab) | Humano revisa e aplica | Baixo e rápido |
| Aplica sozinho | O agente | Alto: um erro vira um incidente maior |

> ✅ **Checkpoint**: self-healing não precisa significar "o agente aplica em produção". Gerar a correção pronta já corta a maior parte do MTTR.

---

## Como está no projeto

### Sugestão por tipo de erro

```python
# tools/k8s_diag.py
@tool("suggest_fix")
def suggest_fix(issue_type: str) -> str:
    """Suggests the appropriate technical resolution in the Kubernetes manifest based on the issue type."""
    remediations = {
        "OOMKilled": "Increase 'resources.limits.memory' to 1Gi in the Deployment spec.",
        "ImagePullBackOff": "Correct the image tag to a valid version or 'latest' in ECR/DockerHub.",
        "CrashLoopBackOff": "Check for missing environment variables (e.g., DB_URL) or Kubernetes Secrets."
    }
    return remediations.get(issue_type, "Review the Readiness Probe and Liveness Probe configurations in the manifest.")
```

É uma mini base de conhecimento: erro conhecido → correção conhecida. A chave precisa bater **exatamente** (`"OOMKilled"`, não `"oom"`); qualquer outra coisa cai na resposta padrão sobre probes.

### A tarefa de correção, com regras estritas

```python
# labs/lab04_troubleshooting.py
architect = get_architect(tools=[write_file])

task_self_healing = Task(
    description="""Com base no diagnóstico do SRE, atue como Arquiteto e gere o arquivo 'checkout-k8s-fix.yaml' com a correção sugerida.
    ATENÇÃO - REGRAS ESTRITAS DE LABORATÓRIO (NÃO DESVIE): 
    1. Gere como 'kind: Deployment'. Nunca 'kind: Pod' solto.
    2. Imagem OBRIGATÓRIA: 'nginx:latest'.
    3. Porta do container e dos probes: 80.
    4. O 'path' dos probes HTTPGet DEVE ser obrigatoriamente '/' (pois o Nginx retorna 404 para '/healthz').
    5. Na API V1, utilize 'initialDelaySeconds'.""",
    expected_output="Manifesto YAML corrigido, validado e persistido no disco.",
    agent=architect
)
```

Cada regra fecha um erro que o modelo costuma cometer:

| Regra | Erro que evita |
| --- | --- |
| `kind: Deployment`, nunca `Pod` | Pod solto não é recriado se morrer, ou seja, não há "healing" |
| Imagem `nginx:latest` | O modelo inventar uma tag que também não existe |
| Porta 80 | Probe numa porta em que ninguém escuta |
| Path `/` | O clássico `/healthz`, que o nginx não tem → probe falha para sempre |
| `initialDelaySeconds` | Campos inventados ou de outra versão da API |

### O resultado

```yaml
# checkout-k8s-fix.yaml
      containers:
      - name: checkout-api
        image: nginx:latest
        ports:
        - containerPort: 80
        livenessProbe:
          httpGet:
            path: /
            port: 80
          initialDelaySeconds: 15
          periodSeconds: 15
        readinessProbe:
          httpGet:
            path: /
            port: 80
          initialDelaySeconds: 5
          periodSeconds: 15
```

A correção real do incidente é a **imagem** (de `versao-que-nao-existe-999` para uma tag válida). As probes são o bônus de robustez. A readiness começa antes da liveness (5 s × 15 s): primeiro confirma que está pronto para tráfego, depois passa a vigiar se travou.

> ✅ **Checkpoint**: quanto mais crítico o artefato, mais **restrições** a tarefa precisa ter. Prompt vago gera YAML criativo, e YAML criativo derruba cluster.

---

## ⚠️ Pegadinhas

- **O arquivo de exemplo é sobrescrito.** Rodar o lab04 regrava `checkout-k8s-fix.yaml`. Se o modelo errar desta vez, você perdeu a versão boa. Use o Git para comparar.
- **"validado" no `expected_output` não valida nada.** Ninguém roda `kubectl apply --dry-run` nem um linter. A palavra só muda o tom da resposta.
- **Regra hardcoded resolve o lab, não o mundo.** "Imagem OBRIGATÓRIA nginx:latest" serve para o laboratório fechar. Num caso real, a imagem certa viria do registry ou do último deploy saudável.
- **Diagnóstico errado, correção errada.** Se a observação do [doc 03](./03-troubleshooting-react-e-observabilidade.md#o-desenho-ideal--o-que-foi-feito) disser "banco", o arquiteto pode adicionar variáveis de banco em vez de corrigir a imagem. As regras estritas é que salvam o lab.

---

## 🧪 Exercício

Antes de entregar, faça o arquiteto validar o próprio YAML. Crie uma tool `validate_k8s_manifest(filename)` que rode `kubectl apply --dry-run=client -f <arquivo>` e devolva o resultado. Dê a tool ao arquiteto e acrescente na tarefa: "valide antes de concluir; se falhar, corrija e grave de novo". É o mesmo laço que ficou de exercício com o Checkov no [projeto 01](../../01-fundamentos-e-iac-copilot/docs/04-compliance-as-code-checkov-e-opa.md#-exercício).

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Base de correções | [`tools/k8s_diag.py`](../tools/k8s_diag.py) | `suggest_fix`, chaves exatas |
| Tarefa com regras estritas | [`labs/lab04_troubleshooting.py`](../labs/lab04_troubleshooting.py) | `task_self_healing` |
| Correção gerada | [`checkout-k8s-fix.yaml`](../checkout-k8s-fix.yaml) | Imagem válida, liveness + readiness |
| Incidente original | [`checkout-broken.yaml`](../checkout-broken.yaml) | O que mudou de um para o outro |

---

⬅️ Anterior: [03 · Troubleshooting com ReAct e observabilidade](./03-troubleshooting-react-e-observabilidade.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [05 · Glossário](./05-glossario.md)**
