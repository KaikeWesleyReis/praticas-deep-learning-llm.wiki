## SUMÁRIO
- [Dicas Gerais](#dicas-gerais)
- [Recomendações](#recomendações) 
	- Pré-processamento
	- Inicialização de pesos
	- Treinamento da rede
	- Hiper-parâmetros gerais de Deep learning
	- Funções de ativação
	- Definição da função Loss
	- Regularização da rede
	- Padrões estabelecidos na arquitetura de redes CNN
- [Procedimentos recomendados antes de qualquer treinamento do modelo](#procedimentos-recomendados-antes-de-qualquer-treinamento-do-modelo)
- [Como fazer busca de bons hiper-parâmetros para a rede](#como-fazer-busca-de-bons-hiper-parâmetros-para-a-rede)
- [Como avaliar o processo de aprendizado durante o treinamento de um modelo](#como-avaliar-o-processo-de-aprendizado-durante-o-treinamento-de-um-modelo)
- [Como avaliar a qualidade do modelo ao final do treinamento](#como-avaliar-a-qualidade-do-modelo-ao-final-do-treinamento)
- [Como aplicar Transfer Learning corretamente](#como-aplicar-transfer-learning-corretamente)
	- Como escolher a forma do Transfer Learning?

## Dicas Gerais
- Cuidado ao desenvolver modelos de DL com conjuntos amostrais pequenos. DL é considerada um ótimo generalizador, mas para isso precisa de uma grande quantidade de dados, caso contrário as chances de **overfitting** são altas.
- Para fazer o conjunto de validação (fugindo do alto custo computacional de uma CV) é feito um split de 50 até 90% do conjunto de treinamento. Essa porcentagem vai depender de alguns fatores como:
	- Conjunto de hiper-parâmetros para ser testado é grande? Quanto maior for, maior o split
	- Cojunto de validação menores recomenda-se usar CV mesmo.
- Saiba que nem sempre modelos profundos será a solução. Aumentar a quantidade de camadas no modelo implica em um aumento de capacidade de aprendizado do modelo, mas sem o devido cuidado isso pode lhe trazer **overfitting** (situação onde uma rede neural de grande capacidade modela o ruído do conjunto de entrada ao invés de modelar apenas a relação entre saída/entrada). Existem formas de controlar isso além do controle de tamanho da rede como:
	- Batch normalization
	- Dropout
	- Noise input
	- Valor do learning rate
	- Regularização
- Pequenas redes são mais complicadas de treinar dado a facilidade de cair em um mínimo local.

## Recomendações
### Pré-processamento
- Para trabalhos com imagem é recomendado centralizar os dados com média zero e normalizar sua escala para [-1, 1] ao longo de cada *feature*.
- Não é comum utilizar pré-processamento com PCA/Whitening em trabalhos com CNN.
- O pré-processamento é realizado no conjunto de treino e então aplicado no conjunto de validação e teste. Furar isso implica em um problema chamado "Data Leakage".
- Avalie formas de usar **Data Augmentation** para aumentar sua quantidade de amostras no banco de dados 

### Inicialização de pesos
- Para inicialização de pesos em uma rede recomenda-se: **Small random numbers** com calibração  √(2/n) onde n é o número de entradas para o neurônio. Em termos de programação:
```
w = np.random.randn(n) * sqrt(2.0/n)
```

### Treinamento de rede
- O recomendado na definição da treinamento para rede é Adam (per-parameter adaptive learning rate methods) que substitui o clássico SGD. Em segundo lugar recomenda-se o SGD baseado no Nesterov Momentum com *Step decay*.
- Não é utilizado nem recomendado métodos de segunda ordem.

### Hiper-parâmetros gerais de Deep learning
- O **learning rate** funciona como um trade-off:
	- Quanto menor for mais seguro será a convergência, porém ele será bem mais lento para alcançar.
	- Quanto maior for mais rápido seria para chegar no objetivo, porém a convergência pode nunca ocorrer.
	- Para definir seu valor durante o SGD, recomenda-se aplicar uma queda no seu valor. A prática recomenda é usar a técnica *Step decay*.
- Por incrível que pareça, o **batch size** é um hiper-parâmetro, porém sua validação é incomum. Geralmente, ele é baseado em restrições de memória (se houver) ou definido com algum valor, por exemplo 32, 64 ou 128. As potências de 2 são mais usadas na prática porque muitas implementações de operações vetorizadas funcionam mais rapidamente quando suas entradas são dimensionadas em potências de 2.

### Funções de ativação
- Na prática use **ReLU**, mas seja cauteloso com o valor do *learning rate* e em situações de problema na rede monitore a fração de "dead units" no seu modelo. Se esse problema se mantém forte em sua aplicação, analise utilizar **Leaky ReLU** ou **Maxout**.
- Nunca use **sigmoid**.
- Você pode tentar usar **tanh**, mas saiba que seu resultado será inferior ao ReLU/Leaky ReLU/Maxout.

### Definição da função Loss
- Ao escolher entre SVM Loss ou Softmax Loss questione o seu problema e verifique qual a função o traduz melhor:
	- **SVM Loss (Hinge Loss)** não se importa muito com os detalhes de separação: seu intuito é simplesmente garantir a margem de distância para a classe correta dado pelo valor de delta em sua fórmula. Adicionar uma penalidade L2-norm no regularizador acaba acrescentando ao classificador a excelente propriedade de margem máxima entre classes existentes na SVM Classifier.
	- **Softmax Loss** nunca estará satisfeito. Como seu cálculo é via probabilidade, sempre será considerado o quanto a classe errada recebeu para então buscar minimizar este valor, garantindo a máxima % para a classe correta sempre.
- As duas funções acima são as mais recomendadas.

## Regularização da rede
- Use **regularização L2** e **dropout** (a versão invertida) para regularizar a rede. Um valor comum para dropout é ```p = 0.5```.
- Em redes menores **dropout** pode ser um problema.
- Use *batch normalization*. Todavia lembre que ela é aplicada ANTES da função de ativação.
- *Dropout*  e *Batch normalization* devem ser usados com cuidados em CNN. Link para o [artigo](https://link.springer.com/article/10.1007/s11042-019-08453-9)

### Padrões e Dicas estabelecidas na arquitetura de redes CNN
- Camadas **POOLING** apresentam um padrão kernel 2x2 e stride igual a 2. Outra variação (não tão comum é kernel 3x3 e stride também igual a 2). Valores maiores que esses implicam em um aumento destrutivo desta camada e não é recomendado.
	- O tipo recomendado/padrão para esta camada é MAX POOLING. Não é recomendado AVERAGE POOLING.
	- Atualmente estuda-se a remoção desta camada, em troca aplica-se um aumento no stride nas camadas CONV. Todavia, o padrão geral ainda utiliza a camada POOLING.
- A arquitetura mais comum para as redes de convolução é:
```
INPUT -> [[CONV -> RELU]*N -> POOL?]*M -> [FC -> RELU]*K -> FC
```
Onde ```*N```,  ```*M``` e  ```*K``` indicam repetições daquela combinação. ```POOL?``` indica a possibilidade de uma camada POOL opcional. De forma geral, esses valores apresentam um intervalo padrão (geralmente):

	0 <= N <= 3
	0 <= M
	0 <= K < 3

- Situações em que ocorrem  2 ou mais camadas de convolução seguidas antes de uma camada de POOL apresentam melhor desempenho para modelos mais profundos, pois geralmente essa sequência é capaz de aprender características mais complexas antes do processo destrutivo de **POOLING**.
- Recomenda-se empilhar CONVs de pequenos filtros ao invés de uma CONV com filtros maiores. Em outras palavras, uma sucessão de CONV com filtros NxN por exemplo pode apresentar melhor desempenho comparado a uma única camada com filtro MxM onde M >> N.  Isso ocorre por dois motivos gerais:
	- Menor quantidade de parâmetros
	- Mais ausência de linearidade no modelo

Todavia, o lado negativo disso é o aumento do custo de memória do modelo.
- Aplicações com **ResNet** ou variações é recomendada no momento (*State of Art*).
- Não seja um herói ao definir uma arquitetura. Ao invés de criar uma arquitetura totalmente nova, você deve olhar a arquitetura que apresenta melhor desempenho na **ImageNet**, baixa-la e fazer o treinamento (*transfer learning*) para o seu conjunto amostral.
- De forma geral, as principais camadas de uma rede convolucional são recomendadas no seguinte formato:
	- A camada **INPUT**, que contém nossa imagem, precisa ser divisível por 2 ao máximo.  Valores comuns são: 32, 64, 96, 224, 384 ou 512.
	- As camadas **CONV** devem usar filtros pequenos, valores padrões são 3x3 ou 5x5, com *stride* unitário e com *zero padding*. Isso garante que esta camada não realize redução nas dimensões de entrada.
		- Filtros maiores como 7x7 são comuns apenas em aplicações específicas e apenas na primeira camada **CONV** (aquela ligada a imagem em si).
	- A camada **POOL** é responsável por diminuir o tamanho espacial da entrada. Sua configuração mais comum (kernel 2x2 com stride igual a 2) é responsável por discartar 75% de ativações de sua entrada (no caso a entrada na camada POOL).

As dicas acima geram uma arquitetura de CNN mais simples de compreender. Situações onde a camada **CONV** também é responsável por diminuir o tamanho espacial a.k.a não usar *zero padding* ou usar *stride* maiores que 1 precisam ser estudadas com mais cautela para garantir que os filtros criados e toda a arquitetura funcione corretamente evitando situações onde antes de chegar ao final por exemplo, a imagem não pode mais ser quebrada. Em outras palavras, as dicas expostas geram arquiteturas com menos dores de cabeça.
- **Porque usar *stride* igual a 1 em nas camadas CONV?** Menores *stride* funcionam melhor na prática, além de fazer com que a redução de espacialidade recaia apenas na camada POOL, deixando que a camada CONV apenas faça transformações.
- **Porque usar *zero padding*?** Para manter as especialidades separadas, isto é: camada POOL responsável apenas por diminuir a espacialidade e CONV responsável apenas pelas transformações. 
	- Deixar as camadas CONV responsáveis apenas por este trabalho traz um aumento de desempenho maior.
	- Previne que informações da borda das imagens se percam rapidamente.
- **Como lidar com os limites de memória?** As dicas expostas acima apresentam um defeito principal: custo de memória aumenta muito rápido. É comum "ignorar" as dicas acima na primeira camada. Geralmente  na primeira utiliza kernels maiores que os recomendados (7x7 por exemplo) e *stride* maior que 1. Portanto, ao definir sua arquitetura faça um cálculo de custo de memorial/computacional do seu modelo.

## Procedimentos recomendados antes de qualquer treinamento do modelo
Antes de colocar sua arquitetura em treinamento 100%, recomenda-se os seguintes testes:
- **Verificação do *Loss***: Garanta que o valor esperado quando se inicializa com pequenos parâmetros a rede, checando o **valor do loss** (VL) sem o termo do regularizador. Por exemplo, no CIFAR-10 com o Softmax classifier seria esperado um VL inicial de 2.302 dado a probabilidade de difusa de 0.1 (10 classes), onde esse valor é calculado: -ln(0.1) = 2.302. Já para o SVM Loss esperasse um VL de 9 (1 para cada classe classificada corretamente). Se não tiver vendo isso, pode ter ocorrido um erro na sua inicialização.
	- Aumentar a força da regularização precisa implicar em um aumento do VL. Isso pode funcionar como uma extensão deste teste.
- ***Overfit* seu modelo em uma pequena quantidade de dados**: Antes de treinar no banco de dados completo, treine em uma porção extremamente pequena e garanta que irá conseguir um VL == 0. Para esse experimento use a regularização zerada para garantir que alcance esse VL.

## Como fazer busca de bons hiper-parâmetros para a rede
- Na implementação da busca ter um controle separatório entre as diversas possibilidades de -hiperparâmetros (HP).
- Use apenas um conjunto para validação no CV. É comum ouvir o termo "cross-validated" para um parâmetro, mas eles estão basicamente assumindo um conjunto apenas de validação. Isso evita a demora de um processo completo de K-Fold CV.
- Busque pelos HP em um intervalo log.
- Prefiram **random search** no lugar de **grid search** visto que é mais rápido e mais eficiente.
- Cuidado com o intervalo de busca. Se tiver achando bons resultados na borda verifique o que aconteceu, pois provavelmente você estará perdendo valores melhores no meio.
- Comece a busca com valores padrões na literatura antes de ir para uma busca mais geral. Além disso recomenda-se fazer essa essa busca com apenas uma época ou duas épocas, visto que alguns HP podem mostrar seus resultados negativos logo de cara. 
	- Para um pŕoximo estágio, aumente a época para 5 por exemplo com um conjunto de HP reduzido e assim sucessivamente.
- Uma forma de melhorar um modelo NN e seus HP por alguns porcentos é aplicar uma tática chamada **Model Ensembles** que consiste em treinar diferentes modelos independentes e avaliar seus resultados. As formas de alcançar isso são:
	- **Mesmo modelo, mas com diferentes inicializações**
		- CV para determinar os melhores HP
		- Treinar N modelos com os melhores HP, mas com inicializações diferentes
		- Menos variedade de modelos distintos
	- **Melhores modelos durante CV**
		- CV para determinar os melhores HP
		- Pegar o Top X melhores modelos. Isso aumenta a variedade de modelos para testar
		- Mais variedade de modelos
	- **Diferentes checkpoints de um mesmo modelo**
		- Usa diferentes pontos do modelo para definir o melhor resultado
		- Barato computacionalmente
	- **Running average of parameters during training**
		- Pode trazer pelo menos 1 ou 2% a mais de qualidade no modelo.

## Como avaliar o processo de aprendizado durante o treinamento de um modelo
- O gradiente durante o processo de treinamento pode ser calculado de duas formas: analiticamente e numericamente. É comum na prática aplicar a formulação analitica para calcular o gradiente e algumas vezes comparar com o seu valor com o resultado numérico através de um processo chamado **Gradient Check**. Caso sua rede comece apresentar problemas, esta é uma das formas de *debug*.
	- Fórmula numérica recomendada: ![image](https://user-images.githubusercontent.com/32513366/78819673-f762bb00-79ac-11ea-9596-172b7f484319.png)
	- O valor do erro relativo (check), lhe diz seu nível de preocupação:
		- erro relativo> 1e-2 geralmente significa que o gradiente provavelmente está errado
		- 1e-2> erro relativo> 1e-4 deve fazer você se sentir desconfortável
		- 1e-4> erro relativo geralmente é bom para objetivos com dobras. Mas se não houver torções (por exemplo, uso de não linearidades de tanh e softmax), então 1e-4 é muito alto.
		- 1e-7 e menos, você deve ser feliz.
	- Ao fazer este *debug* desligue dropout/data augmentation
	- Tenha cuidado para evitar que a regularização domine o resultado da sua **Loss function**
- Acompanhe o **gráfico Valor da função Loss X Épocas**. Esse gráfico te trará insights sobre *batch size*, *learning rate* e *overfitting*.
- Acompanhe o **gráfico de Desempenho do modelo no conjunto de treino e validação X Épocas**. Esse gráfico te trará informações sobre um possível *overfitting*. Será um mal sinal se o erro do conjunto de treino estiver muito menor que o erro do conjunto de validação (possível *overfitting*).
- Acompanhe a **atualização dos pesos** (apenas caso queira uma análise mais completa ou robusta). Recomenda-se que a atualização esteja em volta de 1e-3. Se estiver menor que isso indica que o lr está muito baixo e se estiver maior que isso indica que o lr está muito alto.
- Acompanhe a **Distribuição por camada da função de ativação/gradiente** (apenas caso queira uma análise mais completa ou robusta) para analisar se a inicialização do peso está atrasando ou até parando o processo de aprendizado.  Para fazer isso recomenda-se fazer gráficos de histogramas das ativações/gradientes para todas as camadas. Não será um bom sinal, por exemplo, encontrar distribuições que fogem da natureza da função de ativação utilizada.
	- Exemplo: ao se usar uma *tahn* seria um mal sinal encontrar *units* saturadas ou zeradas.

## Como avaliar a qualidade do modelo ao final do treinamento
- Garanta que o erro no conjunto de teste não apresente uma discrepância tão grande comparado ao erro no conjunto de treino. Isso pode indicar *overfitting*.
- Ao trabalhar com imagens e CNN, recomenda-se aplicar algumas técnicas de visualização rápida como:
	- **Visualização ativações e pesos da primeira camada**: Se trata da forma mais direta de visualização. Um problema que pode ser identificado com este tipo de visualização é que alguns mapas de ativação podem aparecer zerados para diferentes entradas, o que pode indicar filtros mortos, um sintoma de alto lr.
![image](https://user-images.githubusercontent.com/32513366/79121007-a9620480-7d6a-11ea-974a-0ed22dbddcd9.png)
	- **Visualização dos Kernels**: Basicamente visualização de pesos, sendo mais humanamente interpretável na primeira camada CONV. É possível também visualizar os pesos das camadas mais profundas. Um padrão bom para ser encontrado em redes bem treinadas são pesos que apresentam filtros suaves sem padrões ruidosos. A presença de padrões ruidosos podem indicar problemas na baixa regularização do modelo (o que pode levar ao *overfitting*) ou falta de um treinamento mais longo.
![image](https://user-images.githubusercontent.com/32513366/79120967-99e2bb80-7d6a-11ea-89a1-84e4fd00dd83.png)
- Além disso, para melhorar a confiança no modelo de forma qualitativa recomenda-se o uso de t-SNE ou qualquer método Embedding de diminuição de dimensionalidade para visualizar os resultados através de agrupamentos. Para fazer isso, é necessário extrair o *CNN code* de cada imagem (pegar o resultado pré classificação, que se trata de um vetor, e aplicar uma ativação). Depois, utiliza-se o t-SNE para fazer a visualização:
![image](https://user-images.githubusercontent.com/32513366/79121568-f85c6980-7d6b-11ea-8735-913452c61552.png)

## Como aplicar Transfer Learning corretamente
- **Na prática** poucas pessoas treinam uma rede do começo, pois raramente possuem um banco de dados grande o suficiente. É comum "pré-treinar" uma ConvNet em um dataset extremamente grande (ImageNet por exemplo possui 1.2 milhões de imagem com 1000 categorias) e então usar esta rede como uma inicialização ou um extrator de característica fixo para a tarefa de interesse. Os três cenários mais comuns de transferência de aprendizado são:
	- **ConvNet como extrator fixo de características**:  Pega a ConvNet pré-treinada, remove a última camada responsável por definir qual é a classe (penúltima camada/anterior a última camada) correspondente e então considera o restante do modelo como um extrator fixo de características. 
		- *CNN codes* é a relacionado ao resultado desta camada.
		- Depois dessa retirada, você insere uma nova camada para ser treinada.
	- **Fine-tuning the ConvNet**: Basicamente você não remove nada da arquitetura, apenas continua o processo de BP com seu banco de dados para atualizar TODOS os pesos da rede pré-treinada.
		- É possível treinar toda a rede ou manter as camadas iniciais fixadas para evitar *overfitting* e apenas atualizar as camadas mais profundas.
			- Isso é verificado dado ao fato que as *features* das primeiras camadas são mais genéricas como detecção de borda e isto funciona para qualquer classificação. Já as últimas camadas apresentam *features* mais complexas e específicas para o problema.
	- **Pretrained models**: Dado a alta demanda para treinar um modelo na ImageNet (2-3 semanas) é comum as pessoas lançarem na web *ConvNet checkpoints* para o público utilizar a técnica de **Fine-tuning**. *Caffe module* por exemplo possui o *Model Zoo* para esta prática.

### Como escolher a forma do Transfer Learning?
- Diversos fatores influenciam na escolha da metodologia para *Transfer Learning* para seu problema. Os dois fatores mais importantes são:
	- Tamanho do seu banco de dados próprio (grande ou pequeno)
	- Similaridade do seu banco de dados com o banco de dados original (pré-treino)
- Algumas recomendações para os possíveis cenários:
	- **Novo banco de dados é pequeno e similar ao original**: Dado seu banco de dados pequeno, não é uma boa ideia aplica **fine-tune** visto a possibilidade de *overfitting*. Melhor ideia seria criar um classificador linear em cima do *CNN code*.
	- **Novo banco de dados é grande e similar ao original**: É possível aplicar **fine-tune** visto que existe um risco menor de *overfitting* dado ao tamanho do banco de dados.
	- **Novo banco de dados é pequeno e bem diferente do original**: Visto que o conjunto é pequeno, a melhor opção seria treinar um modelo linear. Mas como são conjuntos de dados distintos o melhor a se fazer seria treinar este classificador em um conjunto de ativações em camadas mais internas, visto que as últimas possuem informações específicas para classificação do conjunto original.
	- **Novo banco de dados é grande e bem diferente do original**:  Utiliza o modelo pré-treinado como inicialização de peso para um novo treinamento visto que o banco de dados é grande, ou seja, **fine-tune** todo o modelo.
- Outras **dicas práticas** para utilização de *TL* são expostas abaixo:
	- **Cuidado com as restrições impostas pelo modelo pré-treinado**:  Se você fizer uso de um modelo pré-treinado (MPT), você estará preso a algumas características daquela arquitetura. Por exemplo, você não pode retirar arbitrariamente algumas camadas CONV do modelo. Todavia, algumas mudanças são bem diretas e simples de aplicar: Dado ao *parameter sharing*, você é permitido usar um MPT em imagens de diferentes tamanhos espaciais. 
		- "*This is clearly evident in the case of Conv/Pool layers because their forward function is independent of the input volume spatial size (as long as the strides “fit”). In case of FC layers, this still holds true because FC layers can be converted to a Convolutional Layer*"
	- **Learning rates**: É comum usar lr menores durante o processo de **fine-tune** para os pesos do MPT
		- "*This is because we expect that the ConvNet weights are relatively good, so we don’t wish to distort them too quickly and too much (especially while the new Linear Classifier above them is being trained from random initialization).*"