import { app } from "./app";
import { config } from "./config/env";

app.listen(config.port, config.host, () => {
  console.log(`Node API proxy listening at http://${config.host}:${config.port}`);
});
