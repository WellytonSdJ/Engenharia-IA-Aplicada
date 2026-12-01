# UX writing com IA — um style guide inteiro dentro do prompt

> Este doc cobre a terceira etapa: gerar as mensagens de erro e sucesso do Pix Agendado com tom consistente. Os arquivos são [`prompts/ux-writing-system.md`](../prompts/ux-writing-system.md), [`report/ux-writer-aula-3.md`](../report/ux-writer-aula-3.md) e a saída [`report/pt-BR.json`](../report/pt-BR.json).
>
> **Em 30 segundos**
>
> - **UX writing** é o texto da interface: título do erro, explicação, rótulo do botão.
> - O system prompt carrega o **style guide**: sem culpar o usuário, sempre com próximo passo, glossário de termos fixo.
> - A saída é um **dicionário JSON** (`CHAVE → title/message/action_label`) que o front usa como arquivo de i18n.
> - O modelo **quase** segue as regras. Revise contra o próprio guia, item por item.

---

## O que é

Compare duas mensagens para o mesmo erro:

```text
❌  "Erro: dado inválido."
✅  "Valor excede limite — O valor agendado não pode ser superior a R$ 5.000,00.  [Ajustar valor]"
```

A primeira culpa o usuário e não diz o que fazer. A segunda diz **o que houve** e **o próximo passo**, com um botão que é um verbo.

**Analogia: o manual de atendimento do call center.** Cada atendente fala de um jeito, então a empresa escreve um manual: "nunca diga *o senhor errou*", "sempre ofereça uma saída", "chame de *transferência*, não de *envio*". O system prompt é esse manual, e o LLM é um atendente que lê o manual inteiro antes de cada resposta.

> ✅ **Checkpoint**: mensagem boa = o que aconteceu + o que fazer agora, sem culpa.

---

## Como está no projeto

### O style guide virou regra de prompt

```markdown
<!-- prompts/ux-writing-system.md -->
1. **Sem Culpa (Blameless):**
   - PROIBIDO: "Erro do usuário", "Dado inválido", "Você esqueceu".
   - PERMITIDO: "Não foi possível processar", "Formato não reconhecido".
2. **Resolutivo:**
   - Todo erro deve sugerir o próximo passo (ex: "Tentar novamente", "Verificar conexão").
   - Evite becos sem saída.
3. **Consistência Técnica:**
   - Use "Transferência" (não "Envio").
   - Use "Agendamento" (não "Reserva").
   - Use "Chave Pix" (não "ID").
```

| Regra | Técnica de prompt | Por que funciona |
| --- | --- | --- |
| Blameless | Lista de **proibido × permitido** | Exemplos concretos valem mais que "seja empático" |
| Resolutivo | Exige próximo passo em todo erro | Elimina "becos sem saída" |
| Glossário | Pares "use X, não Y" | O mesmo conceito nunca aparece com dois nomes no app |

### O formato: dicionário pronto para i18n

```json
// prompts/ux-writing-system.md (schema pedido)
{
  "ERROR_KEY_OR_CODE": {
    "title": "Título curto (máx 40 caracteres)",
    "message": "Explicação do problema + Solução (máx 140 caracteres)",
    "action_label": "Texto do botão (Verbo no imperativo)"
  }
}
```

Os **limites de caracteres** são restrição de layout: um título de 80 caracteres quebra o modal no celular. Colocar o limite no schema faz o modelo escrever curto desde o início.

### O pedido de extração

Com o style guide já carregado, o pedido de [`ux-writer-aula-3.md`](../report/ux-writer-aula-3.md) usa **todo o histórico da conversa** (requisito + edge cases do [doc 01](./01-refinamento-de-requisitos-com-ia.md)) como fonte:

```markdown
<!-- report/ux-writer-aula-3.md -->
1. Identifique todos os cenários de erro, validação e exceção de sistema.
2. Identifique os casos de sucesso (feedback positivo).
3. Gere o JSON de mensagens para cada um desses cenários, aplicando rigorosamente as diretrizes do System Prompt atual.
```

### A saída

```json
// report/pt-BR.json (trecho)
"SCHEDULE_PIX_CONNECTION_ERROR": {
  "title": "Problema de conexão",
  "message": "Não foi possível agendar. Verifique sua conexão e tente novamente.",
  "action_label": "Tentar novamente"
},
"SCHEDULE_PIX_CANT_CANCEL_TODAY": {
  "title": "Não é possível cancelar",
  "message": "Este agendamento já está sendo processado e não pode ser cancelado.",
  "action_label": "Ok"
}
```

O nome do arquivo, `pt-BR.json`, não é à toa: é o formato que bibliotecas de internacionalização esperam. Amanhã nasce um `en-US.json` com as mesmas chaves, e o código só faz `t('SCHEDULE_PIX_CONNECTION_ERROR')`.

```text
prompt de UX writing ─► pt-BR.json ─► front: t(chave) ─► tela
                              └────► tradução ─► en-US.json (mesmas chaves)
```

> ✅ **Checkpoint**: a chave é do código; o texto é do UX writer (humano ou IA). Separar os dois é o que permite trocar idioma e tom sem mexer em componente.

---

## ⚠️ Pegadinhas

- **"Ok" não é verbo.** O guia pede `action_label` no imperativo, e três mensagens saíram com `"Ok"`. O modelo segue as regras **quase** sempre. Revise a saída contra o guia, regra por regra; ou peça ao próprio modelo, numa segunda chamada, que audite a saída contra o guia.
- **Regra que só existe na cabeça do time.** Se o glossário não diz "use *Agendamento*, não *Reserva*", o modelo vai variar. Tudo que é consistência precisa estar escrito.
- **JSON editado à mão sem validar.** A última chave do `pt-BR.json` está com indentação diferente, sinal de edição manual. Rode um `JSON.parse` (ou o formatador do editor) antes de commitar.
- **Mensagem técnica vazando.** "Instabilidade no Bacen" (que apareceu no fluxograma) é ótimo para o dev e péssimo para o usuário. O UX writer traduz causa técnica em efeito para quem usa.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Style guide em prompt | [`prompts/ux-writing-system.md`](../prompts/ux-writing-system.md) | Proibido × permitido, glossário, schema com limites |
| Pedido de extração | [`report/ux-writer-aula-3.md`](../report/ux-writer-aula-3.md) | Usa o histórico da conversa como fonte |
| Dicionário de mensagens | [`report/pt-BR.json`](../report/pt-BR.json) | Chaves `SCHEDULE_PIX_*`, os `"Ok"` que escaparam |

---

⬅️ Anterior: [02 · Fluxos com Mermaid](./02-fluxos-com-mermaid.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [04 · Temperature e safety settings](./04-temperature-e-safety-settings.md)**
