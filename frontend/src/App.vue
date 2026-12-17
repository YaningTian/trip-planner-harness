<template>
  <div id="app">
    <header class="app-bar">
      <router-link class="brand" to="/" aria-label="回到旅行规划工作台">
        <span class="brand-mark">✦</span>
        <span><b>Trip Planner</b><small>Agent Harness</small></span>
      </router-link>
      <div class="app-status"><span></span>旅行数据与 Agent 运行中</div>
    </header>
    <main><router-view /></main>
    <footer>Trip Planner Agent Harness · 让每一步旅行决策都有依据</footer>
  </div>
</template>

<style>
:root{font-family:Inter,"PingFang SC","Microsoft YaHei",system-ui,sans-serif;color:#24333a;background:#eef5f4;font-synthesis:none}*{box-sizing:border-box}body{min-width:320px;margin:0}button,input,textarea{font:inherit}a{color:inherit}#app{min-height:100vh}.app-bar{position:sticky;top:0;z-index:20;display:flex;align-items:center;justify-content:space-between;height:64px;padding:0 clamp(18px,5vw,72px);border-bottom:1px solid rgba(212,229,226,.82);background:rgba(250,253,252,.86);backdrop-filter:blur(16px)}.brand{display:flex;align-items:center;gap:10px;text-decoration:none;color:#183b3a}.brand-mark{display:grid;place-items:center;width:35px;height:35px;border-radius:12px;background:linear-gradient(145deg,#0f766e,#3ca68a);box-shadow:0 5px 14px rgba(15,118,110,.24);color:#fff;font-size:20px}.brand b,.brand small{display:block;line-height:1.05}.brand b{font-size:16px;letter-spacing:-.02em}.brand small{margin-top:3px;color:#79908d;font-size:10px;font-weight:700;letter-spacing:.09em;text-transform:uppercase}.app-status{display:flex;align-items:center;gap:7px;color:#62807a;font-size:12px}.app-status span{width:7px;height:7px;border-radius:50%;background:#31a87b;box-shadow:0 0 0 4px #dff5e9}@media(max-width:560px){.app-bar{height:57px;padding:0 16px}.app-status{font-size:0}.app-status span{width:8px;height:8px}footer{padding:20px 14px!important}}footer{padding:28px 20px 32px;color:#79908d;text-align:center;font-size:12px;letter-spacing:.01em}
</style>

