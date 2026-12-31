import graph_loader
import predictor
import numpy
import torch
import copy
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected
from torch_geometric.nn import GCNConv

class GNN_1H(torch.nn.Module):
    def __init__(self, nFeatures, nMotifs, hLayer):
        super().__init__()
        self.conv1 = GCNConv(nFeatures,hLayer)
        self.conv2 = GCNConv(hLayer,nMotifs)
    def forward(self,x,edge_index):
        x = self.conv1(x,edge_index)
        x = torch.relu(x)
        x = self.conv2(x,edge_index)
        return x

def GNN_SingleTrain(graph, size, motifs=None, seed:int=None, verbose:bool=False):
    X = predictor.featureToMatrix(predictor.compute_features(graph))
    if motifs is None:
        motifs = predictor.generate_motifs(size)
        if verbose:
            print("motifs done")
    labels = []
    for motif in motifs:
        labels.append(predictor.featureToLabel(graph,motif))
        if verbose:
            print("doing true labels")
    Y = numpy.column_stack(labels)
    edges=torch.tensor(graph.get_edges().T, dtype=torch.long)
    if not graph.is_directed():
        edges = to_undirected(edges)
    data=Data(  #not necessary but useful, maybe?
        x=torch.tensor(X, dtype=torch.float32),
        edge_index=edges,
        y=torch.tensor(Y,dtype=torch.float32)
    )
    if seed is not None:
        torch.manual_seed(seed)
    model=GNN_1H(data.x.shape[1],data.y.shape[1],32)
    optimizer = torch.optim.Adam(model.parameters(),lr=0.001)
    criterion = torch.nn.BCEWithLogitsLoss()
    model.train()   #not usefull rn, but can be used with dropout
    for epoch in range(1,10):
        print("training in progess")
        optimizer.zero_grad()
        result = model(data.x,data.edge_index)
        loss = criterion(result, data.y)
        loss.backward()
        optimizer.step()
    return model

def GNN_AllTrain(graphs, size, motifs=None, seed:int=None, verbose:bool=False):
    if motifs is None:
        motifs = predictor.generate_motifs(size)
        if verbose:
            print("motifs done")
    tot_vertices=0
    model=None
    params={}
    for g in graphs:
        tot_vertices+=g.num_vertices()
    for g in graphs:
        if verbose:
            print("doing training for next graph")
        local_GNN=GNN_SingleTrain(g,size,motifs=motifs,seed=seed,verbose=verbose)
        local_param=local_GNN.state_dict()
        if model is None:       #initialize global model with same structure as the first one, but sets to zeros values of parameters
            model = copy.deepcopy(local_GNN)
            for i in local_param:
                params[i] = torch.zeros_like(local_param[i])
        for i in local_param:
            params[i]=local_param[i]*(g.num_vertices()/tot_vertices)

    model.load_state_dict(params)   #sets parameters to the (global) model to the ones computed
    return model




def GNN_allMpredict(graph, model, X=None):
    if X is None:
        X = predictor.featureToMatrix(predictor.compute_features(graph))
    edges=torch.tensor(graph.get_edges().T, dtype=torch.long)
    if not graph.is_directed():
        edges = to_undirected(edges)
    data=Data(  #not necessary but useful, maybe?
            x=torch.tensor(X, dtype=torch.float32),
            edge_index=edges
        )
    model.eval()    #not usefull rn, but can be used with dropout
    with torch.no_grad():
        result=model(data.x,data.edge_index)
        prob=torch.sigmoid(result)
    return prob.numpy()

def GNNscore(graph, model, size, motifs=None, Y=None):
    if Y is None:
        if motifs is None:
            motifs = predictor.generate_motifs(size)
        labels = []
        for motif in motifs:
            labels.append(predictor.featureToLabel(graph,motif))
        Y = numpy.column_stack(labels)
    pred=GNN_allMpredict(graph,model)
    nNodes,nMotifs= pred.shape
    scores=[]
    for j in range(nMotifs):
        temp=0
        for i in range(nNodes):
            if (pred[i][j]>=0.5 and Y[i][j]==1)or(pred[i][j]<0.5 and Y[i][j]==0):
                temp+=1
        scores.append(temp/nNodes)
    return numpy.mean(scores)

if __name__ == "__main__":
    train_graphs=[]
    train_graphs.append(graph_loader.load_mtx("../data/bio-celegans/bio-celegans.mtx", directed=False))
    train_graphs.append(graph_loader.load_mtx("../data/bio-yeast/bio-yeast.mtx", directed=False))
    NN= GNN_AllTrain(train_graphs,4,verbose=True)
    ML= predictor.allG_train(train_graphs,4,verbose=True)
    test_graph=graph_loader.load_mtx("../data/bio-diseasome/bio-diseasome.mtx",directed=False)
    results= GNN_allMpredict(test_graph,NN)
    #print(results)
    scoreNN= GNNscore(test_graph,NN,4)
    print("Overall score of GNN is:")
    print(scoreNN)
    scoreML=predictor.overallScore(test_graph,ML,4)
    print("Overall score of ML is:")
    print(scoreML)