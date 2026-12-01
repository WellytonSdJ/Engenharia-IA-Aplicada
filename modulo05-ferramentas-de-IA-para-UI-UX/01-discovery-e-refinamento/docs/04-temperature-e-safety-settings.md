# Temperature e safety settings — os botões ao lado do prompt

> Este doc cobre dois parâmetros que o AI Studio mostra ao lado do prompt e que esta unidade usa: **temperature** (para o pipeline de dados do [doc 05](./05-data-discovery-do-feedback-ao-backlog.md)) e **safety settings**. Já vimos `temperature` aparecer em código no [módulo 02](../../../modulo02-integracao-apis-llms/04-song-highlights/docs/01-langchain.md), sem explicação; aqui ela ganha uma.
>
> **Em 30 segundos**
>
> - O LLM escolhe cada próximo token **sorteando** entre os mais prováveis. **Temperature** controla quão "ousado" é o sorteio.
> - **0** = quase sempre o mais provável → saída repetível. Use para extrair, classificar, gerar JSON.
> - **Alto** (0.7–1+) = mais variedade → bom para ideias, textos, nomes.
> - **Safety settings** são filtros de conteúdo do provedor (assédio, ódio, conteúdo perigoso...), configuráveis por categoria.

---

## O que é temperature

A cada passo, o modelo calcula uma probabilidade para cada token possível e **sorteia** um. Exemplo para completar "O app deu ___":

```text
                 temperature 0         temperature 1          temperature 1.8
"erro"   62%  →  ████████████ sempre   ████████ quase sempre  █████ às vezes
"crash"  25%  →                        ███ às vezes           ████ às vezes
"tela"   10%  →                        █ raramente            ███ às vezes
"pizza"   3%  →                        (quase nunca)          ██ ...às vezes 🍕
```

Temperature **achata ou estica** essa distribuição. Perto de 0, o primeiro colocado ganha sempre. Alto, os azarões ganham chance.

**Analogia: o cozinheiro.** Temperature 0 é o cozinheiro de rede de fast-food: a mesma receita, igual, toda vez. Temperature alta é o chef criativo: cada prato sai diferente, às vezes genial, às vezes estranho.

| Tarefa | Temperature | Por quê |
| --- | --- | --- |
| Classificar ticket, extrair campos, gerar JSON | **0** | Você quer a **mesma** resposta para a mesma entrada |
| Refinar requisito, revisar código | baixa (0–0.3) | Precisão, com um pouco de flexibilidade |
| Copy de marketing, brainstorm, nomes | alta (0.7–1) | Variedade é o objetivo |

> ✅ **Checkpoint**: temperature não é "inteligência". É **aleatoriedade**. Tarefa de dado → 0.

---

## Como está no projeto

Na unidade, a regra é explícita para o pipeline de feedback: ajustar a temperature para **0** "para garantir que a análise seja factual e livre de alucinações". O [`backlog.json`](../data/backlog.json) é resultado disso: rode duas vezes e as categorias e severidades devem bater.

O contraste aparece no [projeto 05](../../05-ia-integrada-ao-app/docs/00-START-HERE.md), onde um flow que **reescreve** conquistas profissionais usa `temperature: 0.8`, porque ali variedade de redação é desejável.

### "Determinístico" com asterisco

| Mito | Realidade |
| --- | --- |
| "Temperature 0 = sempre idêntico" | É **quase** sempre. Detalhes de infraestrutura do provedor podem mudar um token aqui e ali. Por isso o schema e a validação continuam necessários |
| "Temperature 0 = sem alucinação" | Reduz a **variação**, não o erro. Se o modelo acha a resposta errada mais provável, ele vai repeti-la com convicção |

O que a temperature 0 garante de verdade é **reprodutibilidade**: se o backlog saiu errado, você consegue reproduzir e corrigir o prompt.

---

## O que são safety settings

Provedores como o Gemini aplicam **filtros de segurança** na entrada e na saída, por categoria (assédio, discurso de ódio, conteúdo sexual, conteúdo perigoso). No AI Studio, cada categoria tem um nível de bloqueio ajustável.

```text
prompt ─► [filtro de entrada] ─► modelo ─► [filtro de saída] ─► resposta
                 │                                 │
                 └──── bloqueado? resposta vazia + motivo (finish reason) ───┘
```

Por que isso importa num app de banco:

| Situação | O que acontece |
| --- | --- |
| Feedback de usuário com xingamento ("App lixo!", no `raw-feedbacks.json`) | Pode disparar filtro de assédio e o modelo devolver **nada** |
| Filtro muito frouxo num chatbot público | Risco de o app gerar conteúdo ofensivo |

A decisão é de produto: para **analisar** reclamações (entrada interna, saída para o time), afrouxar o filtro de assédio pode ser necessário. Para algo voltado ao usuário final, mantenha os padrões.

> ✅ **Checkpoint**: resposta vazia sem erro? Antes de culpar o prompt, olhe o *finish reason*: pode ter sido o filtro de segurança.

---

## ⚠️ Pegadinhas

- **Temperature alta em pipeline de dados.** Cada rodada classifica o mesmo ticket de um jeito, e ninguém confia no relatório.
- **Achar que temperature 0 dispensa validação.** Ainda precisa de schema e de checagem do JSON (ver [doc 05](./05-data-discovery-do-feedback-ao-backlog.md)).
- **Mexer em temperature *e* top-p ao mesmo tempo.** Top-p é outro jeito de cortar a cauda da distribuição. Ajustar os dois juntos torna difícil saber qual mudou o resultado. Mexa em um.
- **Safety bloqueando sem você perceber.** Em lote, uma linha bloqueada vira uma linha faltando. Conte entradas × saídas.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Pipeline que pede temperature 0 | [`prompts/insights-distiller.md`](../prompts/insights-distiller.md) | Classificação com valores fechados |
| Saída que deve ser reprodutível | [`data/backlog.json`](../data/backlog.json) | Categoria e severidade por ticket |
| Entrada que pode esbarrar em filtro | [`data/raw-feedbacks.json`](../data/raw-feedbacks.json) | `tkt_01` e `tkt_03` |
| Temperature alta, de propósito | [projeto 05 · `src/flows.ts`](../../05-ia-integrada-ao-app/src/flows.ts) | `temperature: 0.8` |

---

⬅️ Anterior: [03 · UX writing com IA](./03-ux-writing-com-ia.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [05 · Data discovery](./05-data-discovery-do-feedback-ao-backlog.md)**
