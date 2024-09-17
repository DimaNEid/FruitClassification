// Function to initialize weights and thresholds
function initializeWeightsAndThresholds(numInputs, numHiddenNeurons, numOutputs) {
    const weightsHidden = generateRandomWeights(numHiddenNeurons, numInputs);
    const thresholdHidden = generateRandomThresholds(numHiddenNeurons);
    const weightsOutput = generateRandomWeights(numOutputs, numHiddenNeurons);
    const thresholdOutput = generateRandomThresholds(numOutputs);

    return { weightsHidden, thresholdHidden, weightsOutput, thresholdOutput };
}


// Function to generate random weights
function generateRandomWeights(rows, cols) {
    return Array.from({ length: rows }, () =>
        Array.from({ length: cols }, () => Math.random() * (2.4 / cols) - (2.4 / (2 * cols)))
    );
}

// Function to generate random thresholds
function generateRandomThresholds(size) {
    return Array.from({ length: size }, () => Math.random() * (2.4 / size) - (2.4 / (2 * size)));
}

// Function to calculate tanh derivative
function tanhDerivative(x) {
    return 1 - Math.tanh(x) ** 2;
}


// ReLU's activation function
function relu(x) {
    return Math.max(0, x);
}

// ReLU derivative function
function reluDerivative(x) {
    return x > 0 ? 1 : 0;
}
// Sigmoid activation function

function sigmoid(x) {
    return 1 / (1 + Math.exp(-x));
}

// Sigmoid derivative
function sigmoidDerivative(x) {
    const sigmoidX = sigmoid(x);
    return sigmoidX * (1 - sigmoidX);
}

function softmax(value) {
    const expValue = Math.exp(value);
    return expValue / (1 + expValue);
}

// Derivative of softmax function
function softmaxDerivative(value) {
    const fx = softmax(value);
    return fx * (1 - fx);
}

function forwardPropagation(inputPattern, weightsHidden, thresholdHidden, weightsOutput, thresholdOutput) {
    let hiddenActivations;
    let outputActivations;

    if(document.getElementById("actFunH").value===("Tanh"))
        // Hidden layer calculation
    {
        console.log(weightsHidden);
        hiddenActivations = weightsHidden.map(row =>
            Math.tanh(row.reduce((sum, weight, i) => sum + weight * inputPattern[i], 0) - thresholdHidden[weightsHidden.indexOf(row)])
        );
    }


    else if(document.getElementById("actFunH").value===("Relu"))
        // Hidden layer calculation
    {  hiddenActivations = weightsHidden.map(row =>
        relu(row.reduce((sum, weight, i) => sum + weight * inputPattern[i], 0) - thresholdHidden[weightsHidden.indexOf(row)])
    );}


    if(document.getElementById("actFunO").value===("Tanh")){
        // Output layer calculation
        outputActivations = weightsOutput.map(row =>
            Math.tanh(row.reduce((sum, weight, i) => sum + weight * hiddenActivations[i], 0) - thresholdOutput[weightsOutput.indexOf(row)])
        );}

    else  if(document.getElementById("actFunO").value===("Sigmoid")){
        // Output layer calculation
        outputActivations = weightsOutput.map(row =>
            sigmoid(row.reduce((sum, weight, i) => sum + weight * hiddenActivations[i], 0) - thresholdOutput[weightsOutput.indexOf(row)])
        );}
    else  if(document.getElementById("actFunO").value===("Softmax")){
        // Output layer calculation
        outputActivations = weightsOutput.map(row =>
            softmax(row.reduce((sum, weight, i) => sum + weight * hiddenActivations[i], 0) - thresholdOutput[weightsOutput.indexOf(row)])
        );}

    return { hiddenActivations, outputActivations };
}

// Function to perform backward propagation and weight training
function backwardPropagation(inputPattern, hiddenActivations, outputActivations, desiredOutput, weightsHidden, weightsOutput, thresholdHidden, thresholdOutput, learningRate) {
    var outputGradient;
    if(document.getElementById("actFunO").value===("Tanh")){
        // Output layer error calculation
        const outputError = desiredOutput.map((d, i) => d - outputActivations[i]);
        outputGradient = outputError.map((error, i) => tanhDerivative(outputActivations[i]) * error);

        // Weight corrections for output layer
        const deltaWeightsOutput = outputGradient.map(og => hiddenActivations.map(ha => learningRate * og * ha));
        weightsOutput = weightsOutput.map((row, i) => row.map((w, j) => w + deltaWeightsOutput[i][j]));}



    else if(document.getElementById("actFunO").value===("Sigmoid")){
        // Output layer error calculation
        const outputError = desiredOutput.map((d, i) => d - outputActivations[i]);
        outputGradient = outputError.map((error, i) => sigmoidDerivative(outputActivations[i]) * error);

        // Weight corrections for output layer
        const deltaWeightsOutput = outputGradient.map(og => hiddenActivations.map(ha => learningRate * og * ha));
        weightsOutput = weightsOutput.map((row, i) => row.map((w, j) => w + deltaWeightsOutput[i][j]));}

    else if(document.getElementById("actFunO").value===("Softmax")){
        // Output layer error calculation
        const outputError = desiredOutput.map((d, i) => d - outputActivations[i]);
        outputGradient = outputError.map((error, i) => softmaxDerivative(outputActivations[i]) * error);

        // Weight corrections for output layer
        const deltaWeightsOutput = outputGradient.map(og => hiddenActivations.map(ha => learningRate * og * ha));
        weightsOutput = weightsOutput.map((row, i) => row.map((w, j) => w + deltaWeightsOutput[i][j]));}


    if(document.getElementById("actFunH").value===("Tanh")){
        // Hidden layer error calculation
        const hiddenError = hiddenActivations.map((ha, i) =>
            tanhDerivative(ha) * weightsOutput.map(row => outputGradient[weightsOutput.indexOf(row)] * row[i]).reduce((sum, x) => sum + x, 0)
        );
        // Weight corrections for hidden layer
        const deltaWeightsHidden = hiddenError.map(he => inputPattern.map(ip => learningRate * he * ip));
        weightsHidden = weightsHidden.map((row, i) => row.map((w, j) => w + deltaWeightsHidden[i][j]));}

    else if(document.getElementById("actFunH").value===("Relu")){
        // Hidden layer error calculation
        const hiddenError = hiddenActivations.map((ha, i) =>
            reluDerivative(ha) * weightsOutput.map(row => outputGradient[weightsOutput.indexOf(row)] * row[i]).reduce((sum, x) => sum + x, 0)
        );
        // Weight corrections for hidden layer
        const deltaWeightsHidden = hiddenError.map(he => inputPattern.map(ip => learningRate * he * ip));
        weightsHidden = weightsHidden.map((row, i) => row.map((w, j) => w + deltaWeightsHidden[i][j]));}


    return { weightsHidden, weightsOutput };
}
let wh;
let wo;
let th;
let to;


function trainNeuralNetwork(trainingData, numHiddenNeurons, learningRate, maxEpochs, errorGoal) {
    const numInputs = trainingData[0].input.length;
    const numOutputs = trainingData[0].desiredOutput.length;

    // Initialize weights and thresholds
    let { weightsHidden, thresholdHidden, weightsOutput, thresholdOutput } = initializeWeightsAndThresholds(numInputs, numHiddenNeurons, numOutputs);

    const errorFunction = document.getElementById('errorFun').value;

    for (let epoch = 0; epoch < maxEpochs; epoch++) {
        let totalError = 0.0;

        for (const dataPoint of trainingData) {
            const inputPattern = dataPoint.input;
            const desiredOutput = dataPoint.desiredOutput;

            // Forward propagation
            const { hiddenActivations, outputActivations } = forwardPropagation(inputPattern, weightsHidden, thresholdHidden, weightsOutput, thresholdOutput);

            // Backward propagation and weight training
            ({ weightsHidden, weightsOutput } = backwardPropagation(inputPattern, hiddenActivations, outputActivations, desiredOutput, weightsHidden, weightsOutput, thresholdHidden, thresholdOutput, learningRate));
            var a = -1;
            var index=0;
            // Error calculation based on user-selected error function
            if (errorFunction === 'MSE') {
                totalError += 0.5 * outputActivations.reduce((sum, oa, i) => {
                    console.log(`Epoch ${epoch + 1}, Data Point ${trainingData.indexOf(dataPoint) + 1}, Output ${i + 1}: ${oa}`);
                    if (oa > a) {
                        a = oa;
                        index++;
                    }
                    return sum + (desiredOutput[i] - oa) ** 2;
                }, 0);
            } else if (errorFunction === 'CrossEntropy') {
                totalError += desiredOutput.reduce((sum, target, i) => {
                    return sum - target * Math.log(outputActivations[i] + 1e-15);
                }, 0);
            }
        }

        // Check for convergence based on error criterion
        const averageError = totalError / trainingData.length;
        console.log(`Epoch ${epoch + 1}, Average Error: ${averageError}`);

        // Check if the average error is below the desired goal
        if (averageError < errorGoal) {
            if (index === 1)
                console.log("Apple");
            if (index === 2)
                console.log("Banana");
            else
                console.log("Orange");
            console.log(`Converged after ${epoch + 1} epochs.`);
            break;
        } else {
            if (index === 1)
                console.log("Apple");
            if (index === 2)
                console.log("Banana");
            else
                console.log("Orange");
        }
    }

    wo = weightsOutput;
    wh = weightsHidden;
    th = thresholdHidden;
    to = thresholdOutput;
    return { weightsHidden, weightsOutput, thresholdHidden, thresholdOutput };
}



// Function to calculate accuracy
function calculateAccuracy(trainingData, weightsHidden, weightsOutput, thresholdHidden, thresholdOutput) {
    let correctPredictions = 0;

    for (const dataPoint of trainingData) {
        const inputPattern = dataPoint.input;
        const desiredOutput = dataPoint.desiredOutput;

        // Forward propagation
        const { outputActivations } = forwardPropagation(inputPattern, weightsHidden, thresholdHidden, weightsOutput, thresholdOutput);

        // Check if the predicted output matches the desired output
        const isCorrect = outputActivations.every((activation, i) => Math.round(activation) === desiredOutput[i]);

        // Increment correctPredictions if the prediction is correct
        if (isCorrect) {
            correctPredictions++;
        }
    }

    // Calculate accuracy as a percentage
    return (correctPredictions / trainingData.length) * 100;
}

/*
const trainingData = [
    { input: [0.9, 0.35], desiredOutput: [1, 0, 0] },  // Example for apple
    { input: [0.6, 0.62], desiredOutput: [0, 1, 0] },  // Example for banana
    { input: [0.3, 0.15], desiredOutput: [0, 0, 1] },  // Example for orange

    { input: [0.9, 0.45], desiredOutput: [1, 0, 0] },  // Example for apple
    { input: [0.6, 0.69], desiredOutput: [0, 1, 0] },  // Example for banana
    { input: [0.3, 0.17], desiredOutput: [0, 0, 1] },  // Example for orange

    { input: [0.8, 0.5], desiredOutput: [1, 0, 0] },  // Example for apple
    { input: [0.5, 0.77], desiredOutput: [0, 1, 0] },  // Example for banana
    { input: [0.2, 0.25], desiredOutput: [0, 0, 1] },  // Example for orange

    { input: [0.7, 0.58], desiredOutput: [1, 0, 0] },  // Example for apple
    { input: [0.4, 0.89], desiredOutput: [0, 1, 0] },  // Example for banana
    { input: [0.1, 0.28], desiredOutput: [0, 0, 1] },  // Example for orange

];
*/

//    Y R O G
 const trainingData = [
     { input: [0.99, 0.45], desiredOutput: [1, 0, 0,0] },  // Example for RedApple         1
     { input: [0.79, 0.72], desiredOutput: [0, 1, 0,0] },  // Example for banana           2
     { input: [0.59, 0.25], desiredOutput: [0, 0, 1,0] },  // Example for orange           3
     { input: [0.39, 0.1], desiredOutput:  [0, 0, 0,1] },  // Example for GreenApple       4

     { input: [0.9, 0.45], desiredOutput: [1, 0, 0,0] },  // Example for RedApple          5
     { input: [0.7, 0.79], desiredOutput: [0, 1, 0,0] },  // Example for banana            6
     { input: [0.5, 0.27], desiredOutput: [0, 0, 1,0] },  // Example for orange            7
     { input: [0.3, 0.12], desiredOutput: [0, 0, 0,1] },  // Example for GreenApple        8

     { input: [0.89, 0.6], desiredOutput:  [1, 0, 0,0] },  // Example for RedApple         9
     { input: [0.69, 0.87], desiredOutput: [0, 1, 0,0] },  // Example for banana           10
     { input: [0.49, 0.35], desiredOutput: [0, 0, 1,0] },  // Example for orange           11
     { input: [0.29, 0.15], desiredOutput: [0, 0, 0,1] },  // Example for GreenApple       12

     { input: [0.8, 0.68], desiredOutput: [1, 0, 0,0] },  // Example for RedApple          13
     { input: [0.6, 0.99], desiredOutput: [0, 1, 0,0] },  // Example for banana            14
     { input: [0.4, 0.38], desiredOutput: [0, 0, 1,0] },  // Example for orange            15
    { input: [0.17, 0.17], desiredOutput:[0, 0, 0,1] },  // Example for GreenApple        16
 ];


const numHiddenNeurons = document.getElementById("neurons").value;
const learningRate = document.getElementById("learningRate").value;
const maxEpochs = document.getElementById("epochs").value;
const errorGoal = document.getElementById("goal").value;
function  doo(){
    const numHiddenNeurons = document.getElementById("neurons").value;
    const learningRate = document.getElementById("learningRate").value;
    const maxEpochs = document.getElementById("epochs").value;
    const errorGoal = document.getElementById("goal").value;

    const { weightsHidden, weightsOutput, thresholdHidden, thresholdOutput } = trainNeuralNetwork(trainingData, numHiddenNeurons, learningRate, maxEpochs, errorGoal);


    const accuracy = calculateAccuracy(trainingData, weightsHidden, weightsOutput, thresholdHidden, thresholdOutput);

    console.log(`Training Accuracy: ${accuracy.toFixed(2)}%`);
    console.log(weightsOutput);
    document.getElementById("accuracy").innerHTML="Accuracy :"+ calculateAccuracy(trainingData, weightsHidden, weightsOutput, thresholdHidden, thresholdOutput)+"%";
}

// function testNeuralNetwork(inputPattern, weightsHidden, thresholdHidden, weightsOutput, thresholdOutput) {
//
//     // Forward propagation during testing
//     const { outputActivations } = forwardPropagation(inputPattern, weightsHidden, thresholdHidden, weightsOutput, thresholdOutput);
//     return outputActivations;
// }

/*
function testFruit() {

    const sweetness = parseFloat(document.getElementById('sweetness').value);
    const color = parseFloat(document.getElementById('color').value);


    if (isNaN(sweetness) || isNaN(color) || sweetness < 0 || sweetness > 1 || color < 0 || color > 1) {
        alert('Invalid input. Please enter valid values between 0.0 and 1.0.');
        return;
    }
   // let { weightsHidden, thresholdHidden, weightsOutput, thresholdOutput } = initializeWeightsAndThresholds(2, numHiddenNeurons, 3);

    const inputPattern = [sweetness, color];
    const { outputActivations } =forwardPropagation(inputPattern, wh, th, wo, to);
    const predictedOutput = outputActivations;


    const maxIndex = predictedOutput.indexOf(Math.max(...predictedOutput));

    const classLabels = ['Apple', 'Banana', 'Orange'];
    const classColors = ['#C70039', '#ffdd00', '#FF5733'];


    const outputElement = document.getElementById('predictedOutput');
    outputElement.textContent = `Predicted Fruit: ${classLabels[maxIndex]}`;
    outputElement.style.color = classColors[maxIndex];

    const isValid = checkValidChoice(classLabels[maxIndex], color, sweetness);


    if (isValid) {
        alert('Test passed! The predicted fruit is valid.');
        console.log('Valid');
    } else {
        alert('Test failed! The predicted fruit is not valid.');
        console.log('Not Valid');
    }

}

const fruitCorrectRanges = {
    "Apple": {
        "color": [0.4, 0.59],
        "sweetness": [0.7, 0.99]
    },
    "Orange": {
        "color": [0.1, 0.39],
        "sweetness": [0.1, 0.399]
    },
    "Banana": {
        "color": [0.6, 0.9],
        "sweetness": [0.4, 0.69]
    }
}

function checkValidChoice(fruitName, fruitColor, fruitSweetness){
    if(fruitName === "Apple"){
        if (fruitColor >= fruitCorrectRanges.Apple.color[0] && fruitColor <= fruitCorrectRanges.Apple.color[1]){
            if (fruitSweetness >= fruitCorrectRanges.Apple.sweetness[0] && fruitSweetness <= fruitCorrectRanges.Apple.sweetness[1]){
                return true;
            }
        }
        return false;
    }
    else if(fruitName === "Orange"){
        if (fruitColor >= fruitCorrectRanges.Orange.color[0] && fruitColor <= fruitCorrectRanges.Orange.color[1]){
            if (fruitSweetness >= fruitCorrectRanges.Orange.sweetness[0] && fruitSweetness <= fruitCorrectRanges.Orange.sweetness[1]){
                return true;
            }
        }
        return false;
    }
    else if (fruitName === "Banana"){
        if (fruitColor >= fruitCorrectRanges.Banana.color[0] && fruitColor <= fruitCorrectRanges.Banana.color[1]){
            if (fruitSweetness >= fruitCorrectRanges.Banana.sweetness[0] && fruitSweetness <= fruitCorrectRanges.Banana.sweetness[1]){
                return true;
            }
        }
        return false;
    }
    return false;
}
*/

 function testFruit() {

     const sweetness = parseFloat(document.getElementById('sweetness').value);
     const color = parseFloat(document.getElementById('color').value);

     if (isNaN(sweetness) || isNaN(color) || sweetness < 0 || sweetness > 1 || color < 0 || color > 1) {
        alert('Invalid input. Please enter valid values between 0.0 and 1.0.');
        return;
    }
    // let { weightsHidden, thresholdHidden, weightsOutput, thresholdOutput } = initializeWeightsAndThresholds(2, numHiddenNeurons, 3);

     const inputPattern = [sweetness, color];
    const { outputActivations } =forwardPropagation(inputPattern, wh, th, wo, to);
     const predictedOutput = outputActivations;


     const maxIndex = predictedOutput.indexOf(Math.max(...predictedOutput));

     const classLabels = ['Apple', 'Banana', 'Orange','Green Apple'];
     const classColors = ['#C70039', '#ffdd00', '#FF5733','#00ff00'];


     const outputElement = document.getElementById('predictedOutput');
     outputElement.textContent = `Predicted Fruit: ${classLabels[maxIndex]}`;
    outputElement.style.color = classColors[maxIndex];

     const isValid = checkValidChoice(classLabels[maxIndex], color, sweetness);


     if (isValid) {
         alert('Test passed! The predicted fruit is valid.');
         console.log('Valid');
     } else {
        alert('Test failed! The predicted fruit is not valid.');
         console.log('Not Valid');
     }

 }

 const fruitCorrectRanges = {
     "Apple": {
         "color": [0.5, 0.69],
         "sweetness": [0.8, 0.99]
     },
     "Banana": {
         "color": [0.7, 0.99],
         "sweetness": [0.7, 0.99]
     },
     "Orange": {
         "color": [0.3, 0.49],
         "sweetness": [0.4, 0.49]
     },
     "Green Apple": {
        "color": [0.1, 0.29],
         "sweetness": [0.1, 0.39]
     }
 }

 function checkValidChoice(fruitName, fruitColor, fruitSweetness){
     if(fruitName === "Apple"){
         if (fruitColor >= fruitCorrectRanges.Apple.color[0] && fruitColor <= fruitCorrectRanges.Apple.color[1]){
             if (fruitSweetness >= fruitCorrectRanges.Apple.sweetness[0] && fruitSweetness <= fruitCorrectRanges.Apple.sweetness[1]){
                 return true;
             }
        }
         return false;
     }
     else if(fruitName === "Orange"){
         if (fruitColor >= fruitCorrectRanges.Orange.color[0] && fruitColor <= fruitCorrectRanges.Orange.color[1]){
             if (fruitSweetness >= fruitCorrectRanges.Orange.sweetness[0] && fruitSweetness <= fruitCorrectRanges.Orange.sweetness[1]){
                 return true;
             }
         }
         return false;
     }
     else if (fruitName === "Banana"){
         if (fruitColor >= fruitCorrectRanges.Banana.color[0] && fruitColor <= fruitCorrectRanges.Banana.color[1]){
             if (fruitSweetness >= fruitCorrectRanges.Banana.sweetness[0] && fruitSweetness <= fruitCorrectRanges.Banana.sweetness[1]){
                 return true;
             }
         }
        return false;
     }
     else if(fruitName === "Green Apple"){
        if (fruitColor >= fruitCorrectRanges.Orange.color[0] && fruitColor <= fruitCorrectRanges.Orange.color[1]){
             if (fruitSweetness >= fruitCorrectRanges.Orange.sweetness[0] && fruitSweetness <= fruitCorrectRanges.Orange.sweetness[1]){
                 return true;
             }
        }
         return true;
     }
     return false;

 }