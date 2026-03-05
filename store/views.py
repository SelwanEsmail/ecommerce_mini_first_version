from django.contrib import messages
from django.contrib.auth.decorators import login_required, user_passes_test
from django.db import transaction
from django.db.models import F
from django.shortcuts import get_object_or_404, redirect, render
from .forms import SignUpForm
from django.contrib.auth import login

from .models import Product, CartItem, Order, OrderItem

def home(request):
     return render(request, 'store/index.html')
 
def about(request):
     return render(request, 'store/about.html')
    
def product_list(request):
    # عرض المنتجات “المتاحة فقط”
    products = Product.objects.filter(is_active=True, stock__gt=0).order_by('-created_at')
    return render(request, 'store/product_list.html', {'products': products})


def product_detail(request):
    # product = get_object_or_404(Product, id=product_id, is_active=True)
    return render(request, 'store/product_details.html')



def cart_view(request):
   
    return render(request, 'store/shoping-cart.html')



def checkout(request):
    

    return render(request, 'store/checkout.html')


def wishlist(request):
    wishlist
    return render(request, 'store/wishlist.html')
