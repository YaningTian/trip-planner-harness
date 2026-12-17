import { createApp } from 'vue'
import { createRouter, createWebHistory } from 'vue-router'
import {
  Affix, Alert, BackTop, Button, Card, Collapse, Descriptions, Divider, Dropdown,
  Empty, Input, InputNumber, List, Menu, Space, Tag
} from 'ant-design-vue'
import 'ant-design-vue/dist/reset.css'
import App from './App.vue'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    {
      path: '/',
      name: 'Home',
      component: () => import('./views/Home.vue')
    },
    {
      path: '/result',
      name: 'Result',
      component: () => import('./views/Result.vue')
    }
  ]
})

const app = createApp(App)

app.use(router)
const components: Record<string, unknown> = {
  'a-affix': Affix, 'a-alert': Alert, 'a-back-top': BackTop, 'a-button': Button,
  'a-card': Card, 'a-collapse': Collapse, 'a-collapse-panel': Collapse.Panel,
  'a-descriptions': Descriptions, 'a-descriptions-item': Descriptions.Item,
  'a-divider': Divider, 'a-dropdown': Dropdown, 'a-empty': Empty,
  'a-input': Input, 'a-textarea': Input.TextArea, 'a-input-number': InputNumber,
  'a-list': List, 'a-list-item': List.Item, 'a-menu': Menu,
  'a-menu-item': Menu.Item, 'a-sub-menu': Menu.SubMenu, 'a-space': Space, 'a-tag': Tag
}
for (const [name, component] of Object.entries(components)) app.component(name, component as never)

app.mount('#app')

