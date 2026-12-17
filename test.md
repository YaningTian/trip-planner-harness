从上海虹桥出发，前往苏州，11.3上午出发，11.5下午返回

从上海虹桥出发，前往杭州，11.4上午出发，11.6下午返回，


systemctl --user start trip-planner-qdrant.service
systemctl --user status trip-planner-qdrant.service

cd /home/yaningtian/works/travel/trip-planner-harness/backend
source venv/bin/activate
python run.py

cd /home/yaningtian/works/travel/trip-planner-harness/frontend
npm ci
npm run dev