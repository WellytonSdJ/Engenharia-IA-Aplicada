# Fluxos com Mermaid — diagrama que mora no git

> Este doc cobre a segunda etapa do refinamento: transformar a análise do [doc 01](./01-refinamento-de-requisitos-com-ia.md) num fluxograma. O arquivo é [`report/mermaid-detalhado-aula-2.md`](../report/mermaid-detalhado-aula-2.md).
>
> **Em 30 segundos**
>
> - **Mermaid** é uma linguagem de texto que vira diagrama. Diagrama como código: dá diff, dá PR, dá histórico.
> - O LLM é ótimo em gerar Mermaid porque é **texto estruturado**, e ele já leu milhares de exemplos.
> - O prompt fixa a **semântica visual**: retângulo = ação, losango = decisão, classes de cor para erro e sucesso.
> - A IA erra sintaxe. Sempre **renderize** antes de confiar.

---

## O que é

```mermaid
graph TD
    A[Usuário digita valor] --> B{Valor > R$ 5.000?}
    B -- Sim --> C[Erro: limite excedido]
    B -- Não --> D[Selecionar data]
```

Esse bloco acima, num GitHub ou no preview do VS Code, aparece como desenho. No arquivo, é só texto.

**Analogia: partitura × gravação.** Um PNG do fluxograma é a gravação: bonito, mas para mudar uma nota você regrava tudo. O Mermaid é a partitura: qualquer músico (dev, PO, IA) edita uma linha e o desenho se refaz.

| Desenho em ferramenta visual | Mermaid |
| --- | --- |
| Arquivo binário, diff inútil | Texto, diff linha a linha |
| Só quem tem a ferramenta edita | Qualquer editor de texto |
| IA não lê nem escreve bem | IA lê e escreve muito bem |
| Fica desatualizado em outra pasta | Mora ao lado do código/ticket |

> ✅ **Checkpoint**: Mermaid = diagrama como código. O LLM gera, o git versiona, o GitHub renderiza.

---

## O vocabulário mínimo

| Sintaxe | Significa | Uso no fluxo do Pix |
| --- | --- | --- |
| `graph TD` | Grafo de cima para baixo (*top-down*) | Orientação pedida no prompt |
| `Id[Texto]` | Retângulo: ação ou processo | `InputAmount[Inserir Valor R$]` |
| `Id{Texto}` | Losango: decisão | `ValidateLimit{Valor > R$ 5.000,00?}` |
| `Id((Texto))` | Círculo: início/fim | `Start((Início))` |
| `A --> B` | Seta | fluxo normal |
| `A -- Sim --> B` | Seta com rótulo | saída de uma decisão |
| `A -.-> B` | Seta tracejada | "volta para" (relacionamento de erro) |
| `classDef error fill:#f96` | Define uma classe de estilo | cor de erro |
| `Id[...]:::error` | Aplica a classe ao nó | pinta o nó de erro |
| `%% texto` | Comentário | anotações no código do diagrama |

---

## Como está no projeto

### O prompt de follow-up

O fluxo foi pedido **na mesma conversa** da análise. Por isso o prompt diz "com base na análise que acabamos de gerar acima": a análise do doc 01 é o contexto.

```markdown
<!-- report/mermaid-detalhado-aula-2.md -->
1. **Orientação:** Top-Down (`graph TD`).
2. **Cobertura:** Deve cobrir o "Caminho Feliz" (Sucesso) e TODOS os "Caminhos Infelizes" (Erros de API, Validação, Timeout, Falta de Saldo) identificados na análise anterior.
3. **Estados de Interface:** Represente claramente telas de *Loading*, *Empty State* e *Feedback de Erro*.
4. **Estilização Semântica:**
   - Use nós retangulares `[]` para Ações do Usuário ou Processos do Sistema.
   - Use losangos `{}` para Decisões de Lógica de Negócio (ex: "Tem saldo?", "API Online?").
```

E fecha com: "Apenas o bloco de código Markdown pronto para renderização. Não inclua explicações em texto." Mesmo princípio do formato de saída do doc 01: **saída que dá para colar direto** no lugar certo.

### O resultado: estilos com significado

```text
%% report/mermaid-detalhado-aula-2.md (trecho)
classDef error fill:#f96,stroke:#333,stroke-width:2px;
classDef success fill:#9f6,stroke:#333,stroke-width:2px;
classDef uiState fill:#e1f5fe,stroke:#01579b,stroke-width:1px;

API_Response -- 201 Created --> SuccessScreen[UI: Tela de Comprovante]:::success
API_Response -- 403 Forbidden --> ErrorBusiness[UI: Erro - Saldo Insuficiente/Regra de Risco]:::error
API_Response -- 429/500 --> ErrorServer[UI: Erro - Instabilidade no Bacen]:::error
API_Response -- Timeout --> ErrorTimeout[UI: Feedback - Verificar Extrato em Instantes]:::error
```

Bate o olho e vê: tudo que é laranja é tela de erro que alguém precisa desenhar e codar. O modelo ainda criou a classe `uiState` sozinho, para estados como loading e empty.

Compare os dois fluxos do projeto:

| Versão | Onde | Tamanho | O que mudou |
| --- | --- | --- | --- |
| 1ª | [`refinamento-pix-aula-1.md`](../report/refinamento-pix-aula-1.md) | ~20 nós | Caminho feliz + poucos erros |
| 2ª | [`mermaid-detalhado-aula-2.md`](../report/mermaid-detalhado-aula-2.md) | ~45 nós | Status HTTP, MFA, loading, empty, cancelamento, estilos |

A segunda versão só existe porque o prompt **exigiu cobertura** ("TODOS os caminhos infelizes") e **estados de UI**.

> ✅ **Checkpoint**: a qualidade do diagrama vem das regras do prompt, não do "talento" do modelo.

---

## ⚠️ Pegadinhas

- **A IA quebra a sintaxe.** No próprio arquivo há um comentário registrando isso: o modelo escreveu um rótulo com chaves, algo como `[Chamada API: DELETE /pix/schedule/{id}]`. Dentro de um nó, `{` abre um losango, e o diagrama inteiro para de renderizar. A versão que ficou usa `/pix/schedule/id`. Se precisar dos caracteres, envolva o texto em aspas: `Id["DELETE /pix/schedule/{id}"]`.
- **Não renderizar antes de commitar.** Cole no [Mermaid Live Editor](https://mermaid.live) ou abra o preview do VS Code. Um erro de sintaxe aparece como um bloco cinza com "Syntax error".
- **Diagrama gigante.** 45 nós já é o limite do legível. Se crescer, quebre em subfluxos (agendamento × cancelamento).
- **IDs repetidos sem querer.** Mermaid usa o ID para ligar setas; dois nós com o mesmo ID viram um só. Peça ao modelo IDs descritivos (`ValidateLimit`, não `B`).

---

## 🧪 Exercício

1. Pegue o fluxo de [`mermaid-detalhado-aula-2.md`](../report/mermaid-detalhado-aula-2.md), troque `/pix/schedule/id` por `/pix/schedule/{id}` e veja quebrar. Conserte com aspas.
2. Peça ao LLM um `sequenceDiagram` (diagrama de sequência) do mesmo fluxo: App → API → Bacen. Qual dos dois ajuda mais o back-end? E o front?

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Primeiro fluxo, enxuto | [`report/refinamento-pix-aula-1.md`](../report/refinamento-pix-aula-1.md) | Seção "Fluxo Lógico" |
| Prompt de follow-up | [`report/mermaid-detalhado-aula-2.md`](../report/mermaid-detalhado-aula-2.md) | Regras de cobertura e de estilo |
| `classDef` e `:::` | [`report/mermaid-detalhado-aula-2.md`](../report/mermaid-detalhado-aula-2.md) | `error`, `success`, `uiState` |
| Erro de sintaxe da IA | [`report/mermaid-detalhado-aula-2.md`](../report/mermaid-detalhado-aula-2.md) | Comentário `%%` antes de `API_Cancel` |

---

⬅️ Anterior: [01 · Refinamento de requisitos com IA](./01-refinamento-de-requisitos-com-ia.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [03 · UX writing com IA](./03-ux-writing-com-ia.md)**
