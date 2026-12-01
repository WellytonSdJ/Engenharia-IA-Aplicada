# Glossário — 01-discovery-e-refinamento

Primeiro glossário do módulo 05. Termos de LLM já cobertos em módulos anteriores (prompt chaining, structured output, prompt injection) estão nos glossários do [módulo 02, projeto 03](../../../modulo02-integracao-apis-llms/03-medical-appointment/docs/05-glossario.md) e do [módulo 02, projeto 05](../../../modulo02-integracao-apis-llms/05-safeguard-prompt-injection/docs/06-glossario.md).

---

## Prompts e parâmetros

| Termo | Definição |
| --- | --- |
| **System instructions** | Instruções que valem para a conversa inteira (papel, regras, formato). Nas APIs, a mensagem com papel `system`. |
| **Papel / tarefa / regras / formato** | As quatro peças que todos os prompts deste módulo têm. |
| **Rubber ducking estruturado** | Usar o LLM, com formato fixo, para achar furos num requisito ou numa ideia. |
| **Structured prompt** | Prompt que descreve o formato de saída (ex.: JSON) no próprio texto. O modelo *tenta* seguir. |
| **Structured output (modo)** | Recurso do provedor/playground que **força** a saída num schema. |
| **Temperature** | Quão aleatório é o sorteio do próximo token. 0 = repetível; alto = variado. |
| **Top-p** | Outro jeito de limitar o sorteio: só considera os tokens que somam p% da probabilidade. |
| **Safety settings** | Filtros de conteúdo do provedor por categoria (assédio, ódio, perigoso...). |
| **Finish reason** | Motivo pelo qual o modelo parou (fim normal, limite de tokens, bloqueio de segurança). |
| **Google AI Studio** | Playground web do Gemini, com campos de system instructions, temperature e structured output. |
| **Prompt versionado** | Prompt guardado no repositório, com histórico e revisão, como código. |
| **Rastreabilidade** | Conseguir ligar a saída à entrada que a gerou (briefing → fluxo; `original_ref` → ticket). |

---

## Produto e UX

| Termo | Definição |
| --- | --- |
| **Caminho feliz (happy path)** | O fluxo em que tudo dá certo. |
| **Caminho infeliz (unhappy path)** | Qualquer fluxo de erro, exceção ou desistência. |
| **Edge case** | Situação rara nas bordas da regra (dia 31 em mês de 30 dias). |
| **Loading / empty / error state** | Os três estados de UI que toda tela que busca dados precisa ter. |
| **Idempotência** | Repetir a mesma requisição não duplica o efeito (`x-idempotency-key`). |
| **MFA** | Autenticação forte com mais de um fator (senha + biometria). |
| **UX writing** | O texto da interface: títulos, mensagens, rótulos de botão. |
| **Blameless** | Mensagem que não culpa o usuário. |
| **Mensagem resolutiva** | Mensagem que sempre indica o próximo passo. |
| **i18n** | Internacionalização: textos fora do código, em arquivos por idioma (`pt-BR.json`). |

---

## Diagramas

| Termo | Definição |
| --- | --- |
| **Mermaid** | Linguagem de texto que vira diagrama; renderizada pelo GitHub e pelo VS Code. |
| **Diagrama como código** | Diagrama guardado em texto, versionável e com diff. |
| **`graph TD`** | Fluxograma de cima para baixo. |
| **`classDef` / `:::classe`** | Define e aplica um estilo visual a nós do Mermaid. |

---

## Dados

| Termo | Definição |
| --- | --- |
| **Data discovery** | Analisar dados de uso para decidir o que construir. |
| **PII** | Dado que identifica uma pessoa (CPF, e-mail, telefone, nome). |
| **LGPD** | Lei Geral de Proteção de Dados, que regula o tratamento de dados pessoais no Brasil. |
| **Sanitização** | Remover PII e ruído de um dataset antes de analisá-lo. |
| **`[REDACTED]`** | Marcador que substitui um dado pessoal removido. |
| **Backlog priorizado** | Lista de trabalho com categoria, severidade e ação, pronta para um board (Jira, Trello). |

---

⬅️ Anterior: [05 · Data discovery](./05-data-discovery-do-feedback-ao-backlog.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: projeto 02, [Por onde começar](../../02-prototipacao-e-design-to-code/docs/00-START-HERE.md)**
