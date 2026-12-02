# AlisMind

Assistente pessoal de IA para Windows, desenvolvido em Python e Streamlit. O
AlisMind reúne conversa com o Gemini (Google AI Studio),
análise de documentos, memória local, tarefas, pesquisa web e fluxos de trabalho
de projeto com ações limitadas e confirmação do usuário.

O AlisMind integra-se diretamente à API oficial do Gemini; não é necessário
instalar um gateway local. Dados digitados ou enviados para análise podem ser
transmitidos ao Google AI Studio.

## Índice

- [Recursos](#recursos)
- [Como os dados e as integrações funcionam](#como-os-dados-e-as-integrações-funcionam)
- [Requisitos](#requisitos)
- [Instalação e execução a partir do código](#instalação-e-execução-a-partir-do-código)
- [Configuração](#configuração)
- [Widget flutuante de análise de tela](#widget-flutuante-de-análise-de-tela)
- [Dados locais e privacidade](#dados-locais-e-privacidade)
- [Testes](#testes)
- [Executável para Windows](#executável-para-windows)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Limitações conhecidas](#limitações-conhecidas)
- [Contribuições](#contribuições)
- [Licença](#licença)

## Recursos

### Conversas

- Conversa diretamente com a API Gemini (Google AI Studio).
- Histórico local pesquisável por título e conteúdo.
- Quando a pessoa pede explicitamente para consultar conversas anteriores,
  trechos relevantes de até duas conversas locais são recuperados para responder.
- Conversas fixáveis e exclusão protegida por confirmação.
- Exportação da conversa atual em Markdown ou texto.
- Atalhos de prompt integrados e favoritos personalizados.
- Opção para incluir ou não contexto da memória local nas solicitações do chat.
- Para reduzir tempo de resposta, o chat mantém até 12 mensagens recentes,
  limita o histórico anterior a 12.000 caracteres e ignora mensagens anteriores
  individuais acima de 4.000 caracteres, sem deixar uma mensagem longa apagar
  mensagens mais recentes menores. Envia diretamente até
  30.000 caracteres de texto extraído de anexos. Anexos maiores são analisados
  em partes, até 300.000 caracteres no total, com várias solicitações ao modelo.
  O timeout padrão é de 45 segundos (60 segundos para imagens).
- Uma única tentativa compactada é feita quando o provedor recusa uma solicitação
  por excesso de contexto; falhas de rede e cota retornam uma mensagem imediata.

### Arquivos, imagens e documentos

- Anexos na conversa e indexação na Central do agente.
- Extração de texto de arquivos de texto e código, PDF, DOCX, XLSX e PPTX.
- Limite de 10 MB por arquivo enviado e limite de 10 Mi caracteres de texto
  extraído por documento.
- Análise de imagens PNG, JPG, GIF e WebP com modelo que aceite visão.
- Comparação de dois documentos de texto, com resumo de linhas adicionadas e
  removidas e visualização das diferenças.
- Busca local por termos nos documentos indexados.

### Organização e produtividade

- Perfil profissional e memórias que a pessoa escolhe salvar.
- Tarefas locais com status, prazo e prioridade.
- Otimização de currículo para um cargo-alvo em português, espanhol ou inglês,
  com download em texto ou PDF.
- Análise de aderência entre currículo e vaga, com uma conversa contextualizada
  para tirar dúvidas sobre o parecer.
- Central global de vagas com pesquisas salvas.
- Pesquisa web com resultados e fontes consultadas, usando Tavily quando uma
  chave de busca estiver configurada. O envio da consulta ao Tavily exige
  confirmação na interface.

### Execução autônoma supervisionada

Na Central do agente, é possível pedir que o AlisMind planeje um fluxo de até
12 etapas. O usuário seleciona quais capacidades podem ser usadas. As ações
disponíveis incluem pesquisar documentos locais, pesquisar na web, criar ou
atualizar tarefas, redigir texto, criar arquivos no projeto e executar
verificações permitidas.

As alterações são limitadas à pasta de projeto autorizada. Caminhos fora dela,
arquivos ocultos e locais protegidos são recusados. Substituir um arquivo
existente, enviar uma consulta web ao Tavily ou executar o build exige
confirmação adicional. Não há execução de comandos arbitrários. A verificação
`unit_tests` executa a suíte Python do projeto autorizado; use-a somente em
projetos cujos testes você considera confiáveis.

### Widget flutuante

O **Assistente de tela** abre uma janela separada, móvel e redimensionável.
Quando a pessoa envia uma pergunta, o widget se oculta, captura a tela inteira,
reduz a imagem em memória e envia a captura junto com a pergunta ao modelo de
visão configurado. A resposta aparece no próprio widget.

A captura é sob demanda: não há monitoramento contínuo. A imagem não é gravada
em arquivo pelo widget; ao fechar a janela, o processo do widget termina.

## Como os dados e as integrações funcionam

O AlisMind usa dois serviços externos independentes:

1. **Gemini (Google AI Studio):** usado para conversas, análise de imagens,
   currículo, planejamento e outras solicitações ao modelo. Requer uma chave de
   API do Google AI Studio.
2. **Tavily:** usado na função de pesquisa web com fontes. Requer uma chave de
   busca.

O modo `auto` ou um campo de modelo vazio usa `gemini-3.5-flash-lite`, que aceita
texto e imagens. É possível informar outro ID de modelo Gemini na barra lateral.

## Requisitos

- Windows.
- Python 3.14.
- Uma chave de API do Google AI Studio (`GEMINI_API_KEY` ou `GOOGLE_API_KEY`).
- Chave Tavily (opcional), para usar a pesquisa web com fontes.

O Streamlit Community Cloud instala as dependências de execução listadas em
[`requirements.txt`](requirements.txt). Para desenvolvimento e para criar o
executável Windows, use [`requirements-build.txt`](requirements-build.txt), que
inclui as dependências de execução e o PyInstaller.

## Instalação e execução a partir do código

Clone o repositório e entre na pasta do projeto:

```powershell
git clone https://github.com/<organizacao>/<repositorio>.git
Set-Location alicemind
```

Crie um ambiente virtual e instale as dependências:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-build.txt
```

Configure a chave do Google AI Studio e inicie o app:

```powershell
$env:GEMINI_API_KEY = "SUA_CHAVE_DO_GOOGLE_AI_STUDIO"
python -m streamlit run app.py
```

O AlisMind abre no navegador e se conecta diretamente ao Gemini. A opção
**Testar conexão**, na barra lateral, envia uma solicitação curta à API.

## Configuração

As configurações podem ser fornecidas como variáveis de ambiente ou, quando
indicado, por um arquivo local `.streamlit/secrets.toml`.

| Variável | Obrigatória | Finalidade |
|---|---:|---|
| `GEMINI_API_KEY` | Sim | Chave do Google AI Studio. `GOOGLE_API_KEY` é aceito como alternativa. |
| `GEMINI_MODEL` | Não | Modelo inicial na interface; vazio ou `auto` usa `gemini-3.5-flash-lite`. |
| `GEMINI_VISION_MODEL` | Não | Modelo Gemini alternativo para mensagens com imagens. |
| `TAVILY_API_KEY` | Não | Credencial para a pesquisa web com fontes. |
| `OMNI_SEARCH_API_KEY` | Não | Nome alternativo aceito para a chave da pesquisa web. |
| `OMNI_MEMORY_DIR` | Não | Pasta alternativa para o banco e os dados locais. |
| `OMNI_PROJECT_DIR` | Não | Pasta inicial do projeto autorizada para os fluxos supervisionados. |

Exemplo de `.env` na raiz do projeto:

```dotenv
GEMINI_API_KEY=sua-chave-do-google-ai-studio
GEMINI_MODEL=gemini-3.5-flash-lite
```

Também é possível configurar a chave em `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "sua-chave-do-google-ai-studio"
GEMINI_MODEL = "gemini-3.5-flash-lite"
TAVILY_API_KEY = "sua-chave-tavily"
```

Remova as configurações que não usar. **Nunca inclua chaves reais, arquivos
`.env` ou `secrets.toml` em commits, issues, capturas de tela ou builds
compartilhados.** Esses arquivos locais estão listados no `.gitignore`.

## Widget flutuante de análise de tela

1. Configure `GEMINI_API_KEY` no ambiente, em `.env` ou em `st.secrets`.
2. Opcionalmente informe outro modelo Gemini em **Modelo Gemini para imagens**.
3. Clique em **Abrir assistente de tela**.
4. Mova ou redimensione a janela e escreva uma pergunta.
5. Clique em **Capturar tela e analisar**. A janela se oculta durante a captura
   para não cobrir o conteúdo.
6. Leia a resposta no widget. Para analisar outra situação, envie outra pergunta;
   cada envio faz uma nova captura.
7. Feche a janela quando terminar.

O widget reduz a imagem para no máximo 1600 pixels no lado maior e tenta manter
o arquivo codificado abaixo de 5 MB. A captura e a pergunta são enviadas à API
Gemini: **“não salvar em disco” não significa que a imagem fica
somente no computador**. O tratamento, retenção ou registro pelo provedor
dependem da política desse serviço.

## Dados locais e privacidade

- No modo fonte, os dados são gravados em `.omni_memory/` por padrão. Defina
  `OMNI_MEMORY_DIR` para escolher outra pasta.
- No executável para Windows, os dados ficam em
  `%LOCALAPPDATA%\Omni\memory`.
- O perfil, memórias, documentos indexados, tarefas, fontes, favoritos,
  checkpoints de fluxos autônomos e log de eventos ficam em um banco SQLite.
- O histórico de cada conversa é armazenado em arquivos JSON.
- Trechos de conversas anteriores só são recuperados quando solicitados
  explicitamente; nesse caso, são incluídos no pedido enviado ao Gemini.
- Os dados locais **não são criptografados**. Não salve senhas ou informações
  altamente sensíveis.
- Quando **Usar memória local no chat** está ativado, trechos relevantes do
  perfil, das memórias e dos documentos locais podem ser incluídos na solicitação
  enviada à API Gemini. Dados de perfil e materiais sobre carreira/currículo só
  entram quando o assunto atual é relacionado; não são usados como contexto
  padrão em conversas gerais. Desative a opção se não quiser incluir contexto local.
- Documentos indexados não são enviados automaticamente só por serem indexados;
  podem ser enviados como contexto quando forem recuperados para uma conversa
  com memória habilitada.
- Anexos, prompts, currículo e captura de tela são enviados ao serviço de IA
  quando solicitados para análise.
- A pesquisa web envia a consulta ao Tavily. Revise as políticas dos provedores
  antes de enviar informações pessoais, profissionais ou confidenciais.
- O servidor local do executável é vinculado a `127.0.0.1`. Isso limita o
  serviço à máquina local, mas não substitui boas práticas de segurança.

## Testes

Com o ambiente virtual ativado, execute a suíte:

```powershell
python -m unittest discover -s tests -v
```

Os testes cobrem extração e validação de arquivos, persistência local, tarefas,
busca e exportação de conversas, payloads Gemini, modelo de visão, widget,
limites dos fluxos autônomos, launcher e geração de currículo em PDF. Os testes
não substituem uma validação manual com a API e os modelos que você pretende usar.

## Executável para Windows

O script de build verifica Python 3.14, instala as dependências e empacota o
aplicativo com PyInstaller. A partir da pasta do projeto, use:

```powershell
.\build_exe.ps1
```

Ou abra `build_exe.cmd` com duplo clique. O resultado é
`dist\AliceMind\AliceMind.exe`. **Distribua a pasta inteira
`dist\AliceMind`**, não somente o executável.

Ao abrir o `.exe`, o AlisMind inicia seu servidor local, abre a interface no
navegador e mostra uma janela de controle. Use **Encerrar AlisMind** na
interface ou na janela de controle para fechar o servidor.

O executável não inclui modelos de IA nem credenciais. Configure
`GEMINI_API_KEY` (ou `GOOGLE_API_KEY`) antes de iniciar o AlisMind.

Consulte [`EXECUTAVEL.md`](EXECUTAVEL.md) para detalhes do processo de build,
armazenamento de dados e execução autônoma.

## Estrutura do projeto

```text
alicemind/
├── app.py                   # Interface Streamlit e navegação principal
├── alice_widget.py          # Widget Tkinter para análise pontual da tela
├── agent_core.py            # Persistência, arquivos, contexto e utilitários
├── agent_executor.py        # Validação de planos, caminhos e verificações
├── core/
│   └── autonomy.py          # Fluxos autônomos limitados e supervisionados
├── data/
│   └── database.py          # Banco local, conversas e relatórios
├── services/
│   └── omni_service.py      # Integração direta com Gemini (Google AI Studio)
├── resume_pdf.py            # Geração de currículo em PDF
├── omni_launcher.py         # Launcher Windows e servidor local
├── omni.spec                # Configuração do PyInstaller
├── requirements.txt         # Dependências de execução (inclui reportlab)
├── requirements-build.txt   # Dependências de execução e PyInstaller
├── tests/                   # Testes automatizados
└── EXECUTAVEL.md            # Instruções detalhadas do executável
```

## Limitações conhecidas

- A qualidade e a disponibilidade das respostas dependem da API Gemini e do
  modelo configurado.
- A análise do widget captura a tela inteira; não há seleção de janela ou
  região. A pessoa deve verificar o que está visível antes de pedir a captura.
- A Central global de vagas pede ao modelo oportunidades atuais, mas o AlisMind
  não verifica programaticamente se cada anúncio continua ativo. Confira os
  links e requisitos diretamente nas fontes antes de se candidatar.
- Os PDFs digitalizados sem camada de texto podem não produzir texto extraível.
- A extração de documentos é textual; não interpreta arquivos executáveis,
  arquivos compactados enviados pelo usuário, imagens dentro de documentos ou
  conteúdo visual de PDFs.
- A execução autônoma não desfaz etapas já concluídas. Se o app fechar no meio
  de uma etapa, retomar pode repeti-la; revise os efeitos antes de continuar.

## Contribuições

Contribuições são bem-vindas. Para propor uma mudança:

1. Abra uma issue descrevendo o problema ou a melhoria.
2. Mantenha alterações pequenas e focadas e inclua testes para novos
   comportamentos.
3. Rode `python -m unittest discover -s tests -v`.
4. Não envie dados locais, chaves, conversas, documentos pessoais, builds ou
   executáveis ao repositório.

## Licença

Distribuído sob a licença MIT. Consulte [`LICENSE`](LICENSE).
