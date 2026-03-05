from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('about', views.about, name='about'),
    path('product_list', views.product_list, name='product_list'),
    path('product_details', views.product_detail, name='product_detail'),
    path('checkout/', views.checkout, name='checkout'),
    path('wishlist/', views.wishlist, name='wishlist'),

    path('cart/', views.cart_view, name='cart_view'),
   
]