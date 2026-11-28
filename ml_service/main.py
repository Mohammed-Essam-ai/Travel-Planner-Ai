from fastapi import FastAPI

app=FastAPI()

@app.post("/")
def home():
    return {'message':'hello from the first endpoint'}



if __name__=='__main__':
    import uvicorn
    uvicorn.run('main:app',reload=True)    
